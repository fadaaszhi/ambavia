use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
    ops::ControlFlow,
};

use derive_more::{From, Into};
use typed_index_collections::{TiSlice, TiVec};

use crate::{
    ast,
    name_resolver::{
        ExpressionIndex, ExpressionListEntry, ExpressionResult as NrEr, Id, NameError, Output,
        PlotKinds, PropertyIndex, RandomSeed, Slider, resolve_names,
    },
    op::Op,
    type_checker::{
        Assignment, Expression, Type, TypeError, TypedExpression, type_check, walk_assignment_ids,
    },
};

#[derive(Debug, Copy, Clone, From, Into, PartialEq)]
pub struct AssignmentIndex(usize);

#[derive(Debug, Clone, PartialEq)]
pub enum PlotKind {
    /// `y = f(x)`
    Normal,
    /// `x = f(y)`
    Inverse,
    /// `(x(t), y(t))`
    Parametric,
    /// `f(x, y) = 0`
    Implicit,
}

#[derive(Debug, PartialEq)]
pub enum AnalysisError {
    NameError(NameError),
    TypeError(TypeError),
    DomainBoundNotANumber(&'static str, Type),
    TodoListPlot,
    TryAddingEqualSign,
    Todo(&'static str),
}

impl Display for AnalysisError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AnalysisError::NameError(e) => e.fmt(f),
            AnalysisError::TypeError(e) => e.fmt(f),
            AnalysisError::DomainBoundNotANumber(bound, ty) => {
                write!(f, "domain {bound} must be {}, not {ty}", Type::Number)
            }
            AnalysisError::TodoListPlot => write!(f, "todo: plotting lists is not implemented yet"),
            AnalysisError::TryAddingEqualSign => {
                write!(f, "try adding an equal sign to turn this into an equation")
            }
            AnalysisError::Todo(feature) => write!(f, "todo: {feature} not implemented yet"),
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum ExpressionResult {
    None,
    Err(AnalysisError),
    Value(Id, Type),
    Slider {
        /// `value` is `None` when there's an error in the slider fields.
        /// When it's `Some`, its type is `Type::Number`
        value: Option<Id>,
        slider: Slider<Result<Id, AnalysisError>>,
    },
    Plot {
        kind: PlotKind,
        value: Id,
        ty: Type,
        parameters: Vec<Id>,
        assignments: Vec<AssignmentIndex>,
    },
}

#[derive(Debug)]
pub struct AnalysisResult {
    pub results: TiVec<ExpressionIndex, ExpressionResult>,
    pub assignments: TiVec<AssignmentIndex, Assignment>,
    pub constants: Vec<AssignmentIndex>,
    pub freevars: HashMap<Id, String>,
    pub builtin_constants: HashMap<String, Id>,
    pub properties: TiVec<PropertyIndex, Result<(Id, Type), AnalysisError>>,
}

pub fn analyze_expression_list<'a>(
    list: &TiSlice<ExpressionIndex, ExpressionListEntry<'a>>,
    builtin_constants: &[(&str, Type)],
    properties: &TiSlice<PropertyIndex, (&'a ast::Expression, RandomSeed)>,
    use_v1_9_scoping_rules: bool,
) -> AnalysisResult {
    let Output {
        assignments,
        results,
        freevars,
        builtin_constants: builtin_constant_ids,
        properties,
    } = resolve_names(
        list,
        &builtin_constants.iter().map(|c| c.0).collect::<Vec<_>>(),
        properties,
        use_v1_9_scoping_rules,
    );
    let (assignments, types) = type_check(
        &assignments,
        &freevars,
        builtin_constants
            .iter()
            .map(|&(name, ty)| (builtin_constant_ids[name], ty)),
    );
    let mut assignments: TiVec<AssignmentIndex, _> = assignments.into();
    let mut next_id = *freevars
        .values()
        .chain(builtin_constant_ids.values())
        .chain(properties.iter().filter_map(|p| p.as_ref().ok()))
        .max()
        .unwrap_or(&Id(0));
    let id_assignments: HashMap<_, _> = assignments
        .iter_enumerated()
        .map(|(i, a)| (a.id, i))
        .collect();

    // We want to find the list of assignments that represent constants in our
    // expression list. We'll do that by finding the assignments that
    // transitively depend on free variables and then excluding those ones
    let mut freevar_dependencies = freevars
        .values()
        .map(|&id| (id, HashSet::from([id])))
        .collect::<HashMap<_, _>>();
    for assignment in &assignments {
        let mut seen = HashSet::new();
        let mut dependencies = HashSet::new();
        _ = walk_assignment_ids(assignment, &mut |id| {
            next_id = next_id.max(id);
            if !seen.contains(&id)
                && let Some(other) = freevar_dependencies.get(&id)
            {
                dependencies.extend(other);
                seen.insert(id);
            }
            ControlFlow::Continue::<()>(())
        });
        freevar_dependencies.insert(assignment.id, dependencies);
    }
    next_id.0 += 1;

    let mut constants = assignments
        .iter_enumerated()
        .filter_map(|(i, a)| freevar_dependencies[&a.id].is_empty().then_some(i))
        .collect::<Vec<_>>();

    let freevar_names = freevars
        .iter()
        .map(|(name, id)| (*id, name.as_str()))
        .collect::<HashMap<_, _>>();

    let results = results
        .into_iter()
        .map(|r| match r {
            NrEr::None => ExpressionResult::None,
            NrEr::Err(e) => ExpressionResult::Err(AnalysisError::NameError(e)),
            NrEr::Value(id) => match types[&id].clone() {
                Ok(ty) => ExpressionResult::Value(id, ty),
                Err(e) => ExpressionResult::Err(AnalysisError::TypeError(e)),
            },
            NrEr::Slider { value, slider } => {
                if let Some(id) = value
                    && let Ok(ty) = types[&id]
                {
                    assert_eq!(
                        ty,
                        Type::Number,
                        "a slider should have only been created if its latex was a number literal"
                    );
                }
                let f = |name, field: Result<Id, NameError>| match field {
                    Ok(id) => match types[&id].clone() {
                        Ok(ty) => {
                            if ty != Type::Number {
                                Err(AnalysisError::TypeError(TypeError::SliderFieldNotANumber(
                                    name, ty,
                                )))
                            } else {
                                Ok(id)
                            }
                        }
                        Err(e) => Err(AnalysisError::TypeError(e)),
                    },
                    Err(e) => Err(AnalysisError::NameError(e)),
                };
                let slider = Slider {
                    min: slider.min.map(|x| f("min", x)),
                    max: slider.max.map(|x| f("max", x)),
                    step: slider.step.map(|x| f("step", x)),
                };
                ExpressionResult::Slider {
                    value: if slider.fields().any(Result::is_err) {
                        None
                    } else {
                        value
                    },
                    slider,
                }
            }
            NrEr::Plot {
                allowed_kinds,
                mut value,
                parameters,
            } => {
                let ty = match types[&value].clone() {
                    Ok(ty) => ty,
                    Err(e) => return ExpressionResult::Err(AnalysisError::TypeError(e)),
                };

                // Figure out plot kind, handling mismatches between expected
                // plot kind and received type
                let kind = match ty {
                    Type::Number | Type::NumberList => {
                        if allowed_kinds.intersects(PlotKinds::NORMAL | PlotKinds::INVERSE) {
                            if ty.is_list() {
                                return ExpressionResult::Err(AnalysisError::TodoListPlot);
                            }
                            if allowed_kinds.contains(PlotKinds::NORMAL) {
                                PlotKind::Normal
                            } else {
                                PlotKind::Inverse
                            }
                        } else if allowed_kinds.intersects(PlotKinds::NONE) {
                            // a=x+y
                            return ExpressionResult::None;
                        } else if allowed_kinds.intersects(PlotKinds::IMPLICIT) {
                            // x+y
                            // y
                            return ExpressionResult::Err(AnalysisError::TryAddingEqualSign);
                        } else {
                            // a+2
                            return ExpressionResult::Err(AnalysisError::NameError(
                                NameError::undefined(parameters.iter().map(|p| freevar_names[p])),
                            ));
                        }
                    }
                    Type::Point2 | Type::Point2List => {
                        if allowed_kinds.intersects(PlotKinds::PARAMETRIC) {
                            if ty.is_list() {
                                return ExpressionResult::Err(AnalysisError::TodoListPlot);
                            }
                            if parameters.is_empty() {
                                // y = (3,4)
                                return ExpressionResult::Value(value, ty);
                            }
                            PlotKind::Parametric
                        } else {
                            // f(t) = (t,t)
                            // y = (x,x)
                            return ExpressionResult::None;
                        }
                    }
                    Type::Point3
                    | Type::Point3List
                    | Type::Polygon
                    | Type::PolygonList
                    | Type::Color
                    | Type::ColorList => {
                        return if allowed_kinds.contains(PlotKinds::PARAMETRIC) {
                            if parameters.is_empty() {
                                // x = polygon([0,1,1],[0,0,1])
                                ExpressionResult::Value(value, ty)
                            } else {
                                // a = polygon([(b,b)])
                                ExpressionResult::Err(AnalysisError::NameError(
                                    NameError::undefined(
                                        parameters.iter().map(|p| freevar_names[p]),
                                    ),
                                ))
                            }
                        } else {
                            // f(p) = polygon(p)
                            // x = polygon([(y,y)])
                            ExpressionResult::None
                        };
                    }
                    Type::Bool | Type::BoolList => {
                        if allowed_kinds.intersects(PlotKinds::IMPLICIT) {
                            if ty.is_list() {
                                return ExpressionResult::Err(AnalysisError::TodoListPlot);
                            }
                            let assignment = &assignments[id_assignments[&value]];
                            let Expression::ChainedComparison {
                                operands,
                                operators,
                            } = &assignment.value.e
                            else {
                                return ExpressionResult::Err(AnalysisError::Todo(
                                    "nontrivial implicit structure",
                                ));
                            };
                            let [operator] = &operators[..] else {
                                return ExpressionResult::Err(AnalysisError::Todo(
                                    "chained implicit",
                                ));
                            };
                            if *operator != ast::ComparisonOperator::Equal {
                                return ExpressionResult::Err(AnalysisError::Todo(
                                    "plotting inequalities",
                                ));
                            }
                            if operands[0].ty != Type::Number || operands[1].ty != Type::Number {
                                return ExpressionResult::Err(AnalysisError::Todo(
                                    "non-number inequality",
                                ));
                            }
                            let id = next_id;
                            next_id.0 += 1;
                            let assignment_index = assignments.next_key();
                            assignments.push(Assignment {
                                id,
                                name: "<implicit plot>".to_string(),
                                value: TypedExpression {
                                    ty: Type::Number,
                                    e: Expression::Op {
                                        operation: Op::SubNumber,
                                        args: operands.clone(),
                                    },
                                },
                            });
                            let freevar_deps = &freevar_dependencies[&value];
                            if freevar_deps.is_empty() {
                                constants.push(assignment_index);
                            }
                            freevar_dependencies.insert(id, freevar_deps.clone());
                            value = id;
                            // TODO a=(y=2y) plots x=0 instead of y=0
                            PlotKind::Implicit
                        } else if allowed_kinds.intersects(PlotKinds::PARAMETRIC) {
                            // a < 2
                            return ExpressionResult::Err(AnalysisError::NameError(
                                NameError::undefined(parameters.iter().map(|p| freevar_names[p])),
                            ));
                        } else {
                            // y = (x=x)
                            // TODO need better errors. something like y=(x=x) should
                            // be a type error ("can't compare number to bool").
                            // perhaps delay all plot categorization to this file instead
                            // of partially doing in name resolver? we'd have more context
                            return ExpressionResult::None;
                        }
                    }
                    _ if ty != Type::EmptyList && allowed_kinds == PlotKinds::IMPLICIT => {
                        // (x,y) = (x,y)
                        // TODO different error message since you can compare them in a piecewise
                        return ExpressionResult::Err(AnalysisError::TypeError(
                            TypeError::CannotCompareTypes(ty, ty),
                        ));
                    }
                    Type::RandomSeed | Type::RandomSeedList => {
                        unreachable!()
                    }
                    Type::EmptyList => return ExpressionResult::Value(value, ty),
                };

                // We want to find the assignments necessary to compute this
                // value that depend on our parameter(s), since constants that
                // we depend on have already been computed and we don't want to
                // unnecessarily compute them again
                let assignments = if parameters
                    .iter()
                    .any(|p| freevar_dependencies[&value].contains(p))
                {
                    let mut value_dependencies = HashSet::from([value]);
                    for assignment in assignments.iter().rev() {
                        if value_dependencies.contains(&assignment.id) {
                            let _ = assignment.value.walk_ids(&mut |id| {
                                if let Some(d) = freevar_dependencies.get(&id)
                                    && parameters.iter().any(|p| d.contains(p))
                                {
                                    value_dependencies.insert(id);
                                }
                                ControlFlow::Continue::<()>(())
                            });
                        }
                    }
                    assignments
                        .iter_enumerated()
                        .filter_map(|(i, a)| value_dependencies.contains(&a.id).then_some(i))
                        .collect()
                } else {
                    vec![]
                };

                ExpressionResult::Plot {
                    kind,
                    value,
                    ty,
                    parameters,
                    assignments,
                }
            }
        })
        .collect();

    let freevars = freevars.into_iter().map(|(k, v)| (v, k)).collect();

    let properties = properties
        .into_iter()
        .map(|p| match p {
            Ok(id) => match types[&id].clone() {
                Ok(ty) => Ok((id, ty)),
                Err(e) => Err(AnalysisError::TypeError(e)),
            },
            Err(e) => Err(AnalysisError::NameError(e)),
        })
        .collect();

    dbg!(AnalysisResult {
        results,
        assignments,
        constants,
        freevars,
        builtin_constants: builtin_constant_ids,
        properties,
    })
}
