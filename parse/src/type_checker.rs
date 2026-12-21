use std::{
    collections::HashMap,
    fmt::{Debug, Display},
    mem,
    ops::ControlFlow,
};

use derive_more::{From, Into};

pub use crate::name_resolver::{ComparisonOperator, SumProdKind};
use crate::{
    name_resolver::{self as nr, Id, Slider},
    op::{Op, OpError, SigSatisfies},
    type_checker::TypeError::PiecewiseConditionNotBool,
};

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum BaseType {
    Number,
    Point2,
    Point3,
    Polygon,
    Color,
    Bool,
    RandomSeed,
    Empty,
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Type {
    Number,
    NumberList,
    Point2,
    Point2List,
    Point3,
    Point3List,
    Polygon,
    PolygonList,
    Color,
    ColorList,
    Bool,
    BoolList,
    RandomSeed,
    RandomSeedList,
    EmptyList,
}

impl Type {
    pub const fn base(self) -> BaseType {
        match self {
            Type::Number | Type::NumberList => BaseType::Number,
            Type::Point2 | Type::Point2List => BaseType::Point2,
            Type::Point3 | Type::Point3List => BaseType::Point3,
            Type::Polygon | Type::PolygonList => BaseType::Polygon,
            Type::Color | Type::ColorList => BaseType::Color,
            Type::Bool | Type::BoolList => BaseType::Bool,
            Type::RandomSeed | Type::RandomSeedList => BaseType::RandomSeed,
            Type::EmptyList => BaseType::Empty,
        }
    }
    pub const fn map_base(self, base: BaseType) -> Self {
        if self.is_list() {
            Self::list_of(base)
        } else {
            Self::single(base)
        }
    }
    pub const fn as_single(self) -> Self {
        Self::single(self.base())
    }
    pub const fn as_list(self) -> Self {
        if self.is_list() {
            self
        } else {
            Self::list_of(self.base())
        }
    }
    pub const fn list_of(base: BaseType) -> Type {
        match base {
            BaseType::Number => Type::NumberList,
            BaseType::Point2 => Type::Point2List,
            BaseType::Point3 => Type::Point3List,
            BaseType::Polygon => Type::PolygonList,
            BaseType::Color => Type::ColorList,
            BaseType::Bool => Type::BoolList,
            BaseType::RandomSeed => Type::RandomSeedList,
            BaseType::Empty => Type::EmptyList,
        }
    }

    pub const fn single(base: BaseType) -> Type {
        match base {
            BaseType::Number => Type::Number,
            BaseType::Point2 => Type::Point2,
            BaseType::Point3 => Type::Point3,
            BaseType::Polygon => Type::Polygon,
            BaseType::Color => Type::Color,
            BaseType::Bool => Type::Bool,
            BaseType::RandomSeed => Type::RandomSeed,
            BaseType::Empty => Type::Number,
        }
    }

    pub const fn is_list(self) -> bool {
        matches!(
            self,
            Type::NumberList
                | Type::Point2List
                | Type::Point3List
                | Type::PolygonList
                | Type::ColorList
                | Type::BoolList
                | Type::EmptyList
        )
    }

    pub const fn plural(self) -> &'static str {
        match self {
            Type::Number => "numbers",
            Type::NumberList => "lists of numbers",
            Type::Point2 => "points",
            Type::Point2List => "lists of points",
            Type::Point3 => "3D points",
            Type::Point3List => "lists of 3D points",
            Type::Polygon => "polygons",
            Type::PolygonList => "lists of polygons",
            Type::Color => "colors",
            Type::ColorList => "lists of colors",
            Type::Bool => "true/false values",
            Type::BoolList => "lists of true/false values",
            Type::RandomSeed => "random seeds",
            Type::RandomSeedList => "lists of random seeds",
            Type::EmptyList => "empty lists",
        }
    }
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Type::Number => "a number",
            Type::NumberList => "a list of numbers",
            Type::Point2 => "a point",
            Type::Point2List => "a list of points",
            Type::Point3 => "a 3D point",
            Type::Point3List => "a list of 3D points",
            Type::Polygon => "a polygon",
            Type::PolygonList => "a list of polygons",
            Type::Color => "a color",
            Type::ColorList => "a list of colors",
            Type::Bool => "a true/false value",
            Type::BoolList => "a list of true/false values",
            Type::RandomSeed => "a random seed",
            Type::RandomSeedList => "a list of random seeds",
            Type::EmptyList => "an empty list",
        })
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct TypedExpression {
    pub ty: Type,
    pub e: Expression,
}

fn te(ty: Type, e: Expression) -> TypedExpression {
    TypedExpression { ty, e }
}

#[derive(Debug, PartialEq, Clone)]
pub enum Expression {
    Number(f64),
    RandomSeed(u64),
    Identifier(Id),
    Slider {
        value: Box<TypedExpression>,
        slider: Slider<Box<TypedExpression>>,
    },
    List(Vec<TypedExpression>),
    ListRange {
        before_ellipsis: Vec<TypedExpression>,
        after_ellipsis: Vec<TypedExpression>,
    },
    Broadcast {
        scalars: Vec<Assignment>,
        vectors: Vec<Assignment>,
        body: Box<TypedExpression>,
    },
    Op {
        operation: Op,
        args: Vec<TypedExpression>,
    },
    ChainedComparison {
        operands: Vec<TypedExpression>,
        operators: Vec<ComparisonOperator>,
    },
    Piecewise {
        test: Box<TypedExpression>,
        consequent: Box<TypedExpression>,
        alternate: Box<TypedExpression>,
    },
    SumProd {
        kind: SumProdKind,
        variable: Id,
        lower_bound: Box<TypedExpression>,
        upper_bound: Box<TypedExpression>,
        body: Body,
    },
    For {
        body: Body,
        lists: Vec<Assignment>,
        index: Id,
    },
    Body(Body),
}

#[derive(Debug, PartialEq, Clone)]
pub struct Assignment {
    pub id: Id,
    pub name: String,
    pub value: TypedExpression,
}

#[derive(Debug, PartialEq, Clone)]
pub struct Body {
    pub assignments: Vec<Assignment>,
    pub value: Box<TypedExpression>,
}

#[derive(Default)]
struct TypeChecker {
    computed_types: HashMap<Id, Result<Type, TypeError>>,
    id_counter: usize,
}
fn binary(operation: Op, left: TypedExpression, right: TypedExpression) -> Expression {
    Expression::Op {
        operation,
        args: vec![left, right],
    }
}

pub fn walk_assignment_ids<B>(
    assignment: &Assignment,
    f: &mut impl FnMut(Id) -> ControlFlow<B>,
) -> ControlFlow<B> {
    f(assignment.id)?;
    assignment.value.walk_ids(f)
}

pub fn walk_assignments_ids<B>(
    assignments: &[Assignment],
    f: &mut impl FnMut(Id) -> ControlFlow<B>,
) -> ControlFlow<B> {
    assignments
        .iter()
        .try_for_each(|a| walk_assignment_ids(a, f))
}

impl TypedExpression {
    pub fn walk_ids<B>(&self, f: &mut impl FnMut(Id) -> ControlFlow<B>) -> ControlFlow<B> {
        fn w<B>(
            es: &[TypedExpression],
            f: &mut impl FnMut(Id) -> ControlFlow<B>,
        ) -> ControlFlow<B> {
            es.iter().try_for_each(|e| e.walk_ids(f))
        }
        match &self.e {
            Expression::Number(_) => {}
            Expression::RandomSeed(_) => {}
            Expression::Identifier(id) => f(*id)?,
            Expression::Slider { value, slider } => {
                value.walk_ids(f)?;
                for field in slider.fields() {
                    field.walk_ids(f)?;
                }
            }
            Expression::List(list) => w(list, f)?,
            Expression::ListRange {
                before_ellipsis,
                after_ellipsis,
            } => {
                w(before_ellipsis, f)?;
                w(after_ellipsis, f)?;
            }
            Expression::Broadcast {
                scalars,
                vectors,
                body,
            } => {
                walk_assignments_ids(scalars, f)?;
                walk_assignments_ids(vectors, f)?;
                body.walk_ids(f)?;
            }
            Expression::Op { args, .. } => w(args, f)?,
            Expression::ChainedComparison { operands, .. } => w(operands, f)?,
            Expression::Piecewise {
                test,
                consequent,
                alternate,
            } => {
                test.walk_ids(f)?;
                consequent.walk_ids(f)?;
                alternate.walk_ids(f)?;
            }
            Expression::SumProd {
                variable,
                lower_bound,
                upper_bound,
                body,
                ..
            } => {
                f(*variable)?;
                lower_bound.walk_ids(f)?;
                upper_bound.walk_ids(f)?;
                walk_assignments_ids(&body.assignments, f)?;
                body.value.walk_ids(f)?;
            }
            Expression::For { body, lists, index } => {
                walk_assignments_ids(lists, f)?;
                walk_assignments_ids(&body.assignments, f)?;
                body.value.walk_ids(f)?;
                f(*index)?;
            }
            Expression::Body(body) => {
                walk_assignments_ids(&body.assignments, f)?;
                body.value.walk_ids(f)?;
            }
        }
        ControlFlow::Continue(())
    }
}

impl TypeChecker {
    fn get_type(&self, id: Id) -> Result<Type, TypeError> {
        self.computed_types.get(&id).unwrap().clone()
    }

    fn create_assignment(&mut self, value: TypedExpression) -> Assignment {
        let id = Id(self.id_counter);
        self.id_counter += 1;
        Assignment {
            id,
            name: "<anonymous>".to_string(),
            value,
        }
    }

    fn insert_computed_type(&mut self, id: Id, ty: Result<Type, TypeError>) {
        let existing = self.computed_types.insert(id, ty);
        assert_eq!(existing, None);
    }

    fn check_body(&mut self, body: &nr::Body) -> Result<Body, TypeError> {
        Ok(Body {
            assignments: body
                .assignments
                .iter()
                .map(|l| {
                    let (id, name, value) =
                        (l.id, l.name.clone(), self.check_expression(&l.value)?);
                    self.insert_computed_type(id, Ok(value.ty));
                    Ok(Assignment { id, name, value })
                })
                .collect::<Result<_, TypeError>>()?,
            value: Box::new(self.check_expression(&body.value)?),
        })
    }

    fn check_expressions(
        &mut self,
        es: &[nr::Expression],
    ) -> Result<Vec<TypedExpression>, TypeError> {
        es.iter()
            .map(|e| self.check_expression(e))
            .collect::<Result<Vec<_>, _>>()
    }

    fn check_expression(&mut self, e: &nr::Expression) -> Result<TypedExpression, TypeError> {
        use BaseType as B;
        fn empty_list<U>(b: B) -> Result<TypedExpression, U> {
            Ok(te(Type::list_of(b), Expression::List(vec![])))
        }

        match e {
            nr::Expression::Number(x) => Ok(te(Type::Number, Expression::Number(*x))),
            nr::Expression::Identifier(id) => {
                Ok(te(self.get_type(*id)?, Expression::Identifier(*id)))
            }
            nr::Expression::Slider { value, slider } => {
                let value = self
                    .check_expression(value)
                    .expect("value latex should have been a number literal");
                assert_eq!(value.ty, Type::Number);
                let mut f = |name, field: &Option<Box<_>>| {
                    if let Some(field) = field.as_ref() {
                        let field = self.check_expression(field)?;
                        if field.ty == Type::Number {
                            Ok(Some(Box::new(field)))
                        } else {
                            Err(TypeError::SliderFieldNotANumber(name, field.ty))
                        }
                    } else {
                        Ok(None)
                    }
                };
                let slider = Slider {
                    min: f("min", &slider.min)?,
                    max: f("max", &slider.max)?,
                    step: f("step", &slider.step)?,
                };
                Ok(te(
                    Type::Number,
                    Expression::Slider {
                        value: Box::new(value),
                        slider,
                    },
                ))
            }
            nr::Expression::List(list) => {
                let list = self.check_expressions(list)?;

                if list.is_empty() {
                    return Ok(te(Type::EmptyList, Expression::List(vec![])));
                }

                let ty = list[0].ty;

                if ty.is_list() {
                    return Err(TypeError::ListOfList(ty));
                }

                for v in &list {
                    if v.ty != ty {
                        return Err(TypeError::MixedListElementTypes);
                    }
                }

                Ok(te(Type::list_of(ty.base()), Expression::List(list)))
            }
            nr::Expression::ListRange {
                before_ellipsis,
                after_ellipsis,
            } => {
                if after_ellipsis.is_empty() {
                    return Err(TypeError::Todo("open-ended ranges like L[4...]"));
                }

                let before_ellipsis = self.check_expressions(before_ellipsis)?;
                let after_ellipsis = self.check_expressions(after_ellipsis)?;

                if before_ellipsis.iter().any(|e| e.ty != Type::Number)
                    || after_ellipsis.iter().any(|e| e.ty != Type::Number)
                {
                    return Err(TypeError::NonArithmeticRange);
                }

                Ok(te(
                    Type::NumberList,
                    Expression::ListRange {
                        before_ellipsis,
                        after_ellipsis,
                    },
                ))
            }
            nr::Expression::ChainedComparison {
                operands,
                operators,
            } => {
                let operands = self.check_expressions(operands)?;
                // Find type for this chain
                let Some(ty) = operands
                    .iter()
                    .find(|o| o.ty.base() != BaseType::Empty)
                    .map(|o| o.ty)
                else {
                    // all empty
                    return empty_list(B::Bool);
                };
                let base = ty.base();

                // Ensure all operands are of said type
                for o in &operands {
                    if o.ty != Type::EmptyList && o.ty.base() != base {
                        return Err(TypeError::CannotCompareTypes(
                            ty.as_single(),
                            o.ty.as_single(),
                        ));
                    }
                }

                // Ensure only valid operators are used
                if base != BaseType::Number {
                    for o in operators {
                        if !matches!(o, ComparisonOperator::Equal | ComparisonOperator::NotEqual) {
                            return Err(TypeError::CannotCompareOperator(ty.as_single(), *o));
                        }
                    }
                }

                if operands.iter().any(|o| o.ty == Type::EmptyList) {
                    return empty_list(B::Bool);
                }

                if operands.iter().any(|o| o.ty.is_list()) {
                    let operands = operands
                        .into_iter()
                        .map(|o| self.create_assignment(o))
                        .collect::<Vec<_>>();
                    let body = Box::new(te(
                        Type::Bool,
                        Expression::ChainedComparison {
                            operands: operands
                                .iter()
                                .map(|o| te(ty.as_single(), Expression::Identifier(o.id)))
                                .collect(),
                            operators: operators.clone(),
                        },
                    ));
                    let (vectors, scalars) =
                        operands.into_iter().partition(|o| o.value.ty.is_list());
                    Ok(te(
                        Type::BoolList,
                        Expression::Broadcast {
                            scalars,
                            vectors,
                            body,
                        },
                    ))
                } else {
                    Ok(te(
                        Type::Bool,
                        Expression::ChainedComparison {
                            operands,
                            operators: operators.clone(),
                        },
                    ))
                }
            }
            nr::Expression::Piecewise {
                test,
                consequent,
                alternate,
            } => {
                let t = self.check_expression(test)?;
                if t.ty.base() != B::Bool && t.ty != Type::EmptyList {
                    return Err(PiecewiseConditionNotBool(t.ty));
                }
                let mut c = self.check_expression(consequent)?;
                let mut a = alternate
                    .as_ref()
                    .map(|a| self.check_expression(a))
                    .transpose()?
                    .unwrap_or_else(|| match c.ty.base() {
                        B::Number => te(Type::Number, Expression::Number(f64::NAN)),
                        B::Point2 => te(
                            Type::Point2,
                            binary(
                                Op::Point2,
                                te(Type::Number, Expression::Number(f64::NAN)),
                                te(Type::Number, Expression::Number(f64::NAN)),
                            ),
                        ),
                        B::Point3 => te(
                            Type::Point3,
                            Expression::Op {
                                operation: Op::Point3,
                                args: vec![
                                    te(Type::Number, Expression::Number(f64::NAN)),
                                    te(Type::Number, Expression::Number(f64::NAN)),
                                    te(Type::Number, Expression::Number(f64::NAN)),
                                ],
                            },
                        ),
                        B::Polygon => te(
                            Type::Polygon,
                            Expression::Op {
                                operation: Op::Polygon,
                                args: vec![te(Type::Point2List, Expression::List(vec![]))],
                            },
                        ),
                        B::Color => te(
                            Type::Color,
                            Expression::Op {
                                operation: Op::Rgb,
                                args: vec![
                                    te(Type::Number, Expression::Number(0.0)),
                                    te(Type::Number, Expression::Number(0.0)),
                                    te(Type::Number, Expression::Number(0.0)),
                                ],
                            },
                        ),
                        B::Bool => te(
                            Type::Bool,
                            Expression::ChainedComparison {
                                operands: vec![
                                    te(Type::Number, Expression::Number(1.0)),
                                    te(Type::Number, Expression::Number(2.0)),
                                ],
                                operators: vec![ComparisonOperator::Equal],
                            },
                        ),
                        B::RandomSeed => te(Type::RandomSeed, Expression::RandomSeed(0)),
                        B::Empty => te(Type::EmptyList, Expression::List(vec![])),
                    });

                match (c.ty == Type::EmptyList, a.ty == Type::EmptyList) {
                    (true, true) => return empty_list(B::Empty),
                    (true, false) => c = te(Type::list_of(a.ty.base()), Expression::List(vec![])),
                    (false, true) => a = te(Type::list_of(c.ty.base()), Expression::List(vec![])),
                    (false, false) => (),
                }

                // turn {test: nonBool, bool} into {test: nonBool, {bool: 1, NaN}}
                if a.ty.base() == B::Bool && c.ty.base() != B::Bool {
                    // TODO this should be restriction type
                    let consequent = Box::new(te(Type::Number, Expression::Number(1.0)));
                    let alternate = Box::new(te(Type::Number, Expression::Number(f64::NAN)));
                    a = if a.ty.is_list() {
                        let t = self.create_assignment(a);
                        let body = Box::new(te(
                            Type::Number,
                            Expression::Piecewise {
                                test: Box::new(te(Type::Bool, Expression::Identifier(t.id))),
                                consequent,
                                alternate,
                            },
                        ));
                        te(
                            Type::NumberList,
                            Expression::Broadcast {
                                scalars: vec![],
                                vectors: vec![t],
                                body,
                            },
                        )
                    } else {
                        te(
                            Type::Number,
                            Expression::Piecewise {
                                test: Box::new(a),
                                consequent,
                                alternate,
                            },
                        )
                    };
                }

                if a.ty.base() != c.ty.base() {
                    return Err(TypeError::PiecewiseBranchMismatch(c.ty, a.ty));
                }

                if t.ty == Type::EmptyList {
                    return Ok(te(c.ty.as_list(), Expression::List(vec![])));
                }

                if !t.ty.is_list() && (c.ty.is_list() == a.ty.is_list()) {
                    return Ok(te(
                        c.ty,
                        Expression::Piecewise {
                            test: Box::new(t),
                            consequent: Box::new(c),
                            alternate: Box::new(a),
                        },
                    ));
                }

                let ty = c.ty.base();
                let t = self.create_assignment(t);
                let c = self.create_assignment(c);
                let a = self.create_assignment(a);
                let body = Box::new(te(
                    Type::single(c.value.ty.base()),
                    Expression::Piecewise {
                        test: Box::new(te(Type::Bool, Expression::Identifier(t.id))),
                        consequent: Box::new(te(Type::single(ty), Expression::Identifier(c.id))),
                        alternate: Box::new(te(Type::single(ty), Expression::Identifier(a.id))),
                    },
                ));
                let (vectors, scalars) = [t, c, a].into_iter().partition(|x| x.value.ty.is_list());
                Ok(te(
                    Type::list_of(ty),
                    Expression::Broadcast {
                        scalars,
                        vectors,
                        body,
                    },
                ))
            }
            nr::Expression::SumProd { .. } => todo!(),
            nr::Expression::For { body, lists, index } => {
                self.insert_computed_type(*index, Ok(Type::Number));

                let lists = lists
                    .iter()
                    .map(|l| {
                        let list = self.check_expression(&l.value)?;

                        if !list.ty.is_list() {
                            return Err(TypeError::ListComprehensionNonListInput(
                                l.name.clone(),
                                list.ty,
                            ));
                        }

                        self.insert_computed_type(l.id, Ok(Type::single(list.ty.base())));
                        let assignment = Assignment {
                            id: l.id,
                            name: l.name.clone(),
                            value: list,
                        };
                        Ok(assignment)
                    })
                    .collect::<Result<_, _>>()?;

                let body = self.check_body(body)?;

                if body.value.ty.is_list() {
                    return Err(TypeError::ListOfList(body.value.ty));
                }

                Ok(te(
                    Type::list_of(body.value.ty.base()),
                    Expression::For {
                        body,
                        lists,
                        index: *index,
                    },
                ))
            }
            nr::Expression::Rng {
                operation,
                seeds,
                args,
            } => {
                use crate::op::OpName;

                let (OpName::Random {
                    expression_seed,
                    position,
                }
                | OpName::Shuffle {
                    expression_seed,
                    position,
                }) = *operation
                else {
                    unreachable!("{operation:?} is not RNG");
                };

                let args = self.check_expressions(args)?;

                let combine = |a, b| {
                    te(
                        Type::RandomSeed,
                        Expression::Op {
                            operation: Op::CombineSeeds,
                            args: vec![a, b],
                        },
                    )
                };
                let hash = |value| {
                    te(
                        Type::RandomSeed,
                        Expression::Op {
                            operation: Op::Hash,
                            args: vec![value],
                        },
                    )
                };

                let expression_seed = te(Type::RandomSeed, Expression::RandomSeed(expression_seed));
                let position = te(Type::RandomSeed, Expression::RandomSeed(position));
                let mut combined_seed = combine(expression_seed, position);

                for id in seeds {
                    let value = te(self.get_type(*id)?, Expression::Identifier(*id));
                    let seed = hash(value);
                    combined_seed = combine(combined_seed, seed);
                }

                let types = args.iter().map(|a| a.ty).collect::<Vec<_>>();

                let no_overload_err = |types: Vec<Type>| {
                    Err(TypeError::OpError(OpError::NoOverload(*operation, types)))
                };

                match operation {
                    OpName::Random { .. } => match &types[..] {
                        // random() -> number
                        [] => {
                            return Ok(te(
                                Type::Number,
                                Expression::Op {
                                    operation: Op::Random,
                                    args: vec![combined_seed],
                                },
                            ));
                        }
                        // random(count: number, seed?: number) -> number[]
                        [Type::Number] | [Type::Number, Type::Number] => {
                            let mut args = args.into_iter();
                            let count = args.next().unwrap();
                            if let Some(seed) = args.next() {
                                combined_seed = combine(combined_seed, hash(seed));
                            }
                            let combined_seed_assignment = self.create_assignment(combined_seed);
                            let indices_assignment = self.create_assignment(te(
                                Type::NumberList,
                                Expression::ListRange {
                                    before_ellipsis: vec![],
                                    after_ellipsis: vec![count],
                                },
                            ));
                            let combined_seed = te(
                                Type::RandomSeed,
                                Expression::Identifier(combined_seed_assignment.id),
                            );
                            let index =
                                te(Type::Number, Expression::Identifier(indices_assignment.id));
                            let rand = te(
                                Type::Number,
                                Expression::Op {
                                    operation: Op::Random,
                                    args: vec![combine(combined_seed, hash(index))],
                                },
                            );
                            return Ok(te(
                                Type::NumberList,
                                Expression::Broadcast {
                                    scalars: vec![combined_seed_assignment],
                                    vectors: vec![indices_assignment],
                                    body: Box::new(rand),
                                },
                            ));
                        }
                        // random(list: T[]) -> T
                        &[list_ty] if list_ty.is_list() => {
                            let (count_op, index_op) = match list_ty.base() {
                                B::Number => (Op::CountNumber, Op::IndexNumberList),
                                B::Point2 => (Op::CountPoint2, Op::IndexPoint2List),
                                B::Point3 => (Op::CountPoint3, Op::IndexPoint3List),
                                B::Polygon => (Op::CountPolygon, Op::IndexPolygonList),
                                B::Color => (Op::CountColor, Op::IndexColorList),
                                B::Bool => (Op::CountBool, Op::IndexBoolList),
                                B::RandomSeed => return no_overload_err(types),
                                B::Empty => {
                                    return Ok(te(Type::Number, Expression::Number(f64::NAN)));
                                }
                            };
                            let mut args = args;
                            let list = args.pop().unwrap();
                            let list_assignment = self.create_assignment(list);
                            let list = || te(list_ty, Expression::Identifier(list_assignment.id));
                            let list_count = te(
                                Type::Number,
                                Expression::Op {
                                    operation: count_op,
                                    args: vec![list()],
                                },
                            );
                            let rand = te(
                                Type::Number,
                                Expression::Op {
                                    operation: Op::Random,
                                    args: vec![combined_seed],
                                },
                            );
                            // list_index = floor(list_count * rand) + 1
                            let list_index = te(
                                Type::Number,
                                Expression::Op {
                                    operation: Op::AddNumber,
                                    args: vec![
                                        te(
                                            Type::Number,
                                            Expression::Op {
                                                operation: Op::Floor,
                                                args: vec![te(
                                                    Type::Number,
                                                    Expression::Op {
                                                        operation: Op::MulNumber,
                                                        args: vec![list_count, rand],
                                                    },
                                                )],
                                            },
                                        ),
                                        te(Type::Number, Expression::Number(1.0)),
                                    ],
                                },
                            );
                            let element = te(
                                list_ty.as_single(),
                                Expression::Op {
                                    operation: index_op,
                                    args: vec![list(), list_index],
                                },
                            );
                            return Ok(te(
                                list_ty.as_single(),
                                Expression::Body(Body {
                                    assignments: vec![list_assignment],
                                    value: Box::new(element),
                                }),
                            ));
                        }
                        // random(list: T[], count: number, seed?: number) -> T[]
                        &[list_ty, Type::Number] | &[list_ty, Type::Number, Type::Number]
                            if list_ty.is_list() =>
                        {
                            let mut args = args.into_iter();
                            let list = args.next().unwrap();
                            let count = args.next().unwrap();
                            if let Some(seed) = args.next() {
                                combined_seed = combine(combined_seed, hash(seed));
                            }

                            let (count_op, index_op) = match list_ty.base() {
                                B::Number => (Op::CountNumber, Op::IndexNumberList),
                                B::Point2 => (Op::CountPoint2, Op::IndexPoint2List),
                                B::Point3 => (Op::CountPoint3, Op::IndexPoint3List),
                                B::Polygon => (Op::CountPolygon, Op::IndexPolygonList),
                                B::Color => (Op::CountColor, Op::IndexColorList),
                                B::Bool => (Op::CountBool, Op::IndexBoolList),
                                B::RandomSeed => return no_overload_err(types),
                                B::Empty => {
                                    return Ok(te(
                                        Type::NumberList,
                                        Expression::Op {
                                            operation: Op::RepeatNumber,
                                            args: vec![
                                                te(Type::Number, Expression::Number(f64::NAN)),
                                                count,
                                            ],
                                        },
                                    ));
                                }
                            };
                            let list_assignment = self.create_assignment(list);
                            let list = || te(list_ty, Expression::Identifier(list_assignment.id));
                            let list_count_assignment = self.create_assignment(te(
                                Type::Number,
                                Expression::Op {
                                    operation: count_op,
                                    args: vec![list()],
                                },
                            ));
                            let list_count = te(
                                Type::Number,
                                Expression::Identifier(list_count_assignment.id),
                            );

                            let combined_seed_assignment = self.create_assignment(combined_seed);
                            let indices_assignment = self.create_assignment(te(
                                Type::NumberList,
                                Expression::ListRange {
                                    before_ellipsis: vec![],
                                    after_ellipsis: vec![count],
                                },
                            ));
                            let combined_seed = te(
                                Type::RandomSeed,
                                Expression::Identifier(combined_seed_assignment.id),
                            );
                            let index =
                                te(Type::Number, Expression::Identifier(indices_assignment.id));
                            let rand = te(
                                Type::Number,
                                Expression::Op {
                                    operation: Op::Random,
                                    args: vec![combine(combined_seed, hash(index))],
                                },
                            );

                            // list_index = floor(list_count * rand) + 1
                            let list_index = te(
                                Type::Number,
                                Expression::Op {
                                    operation: Op::AddNumber,
                                    args: vec![
                                        te(
                                            Type::Number,
                                            Expression::Op {
                                                operation: Op::Floor,
                                                args: vec![te(
                                                    Type::Number,
                                                    Expression::Op {
                                                        operation: Op::MulNumber,
                                                        args: vec![list_count, rand],
                                                    },
                                                )],
                                            },
                                        ),
                                        te(Type::Number, Expression::Number(1.0)),
                                    ],
                                },
                            );
                            let element = te(
                                list_ty.as_single(),
                                Expression::Op {
                                    operation: index_op,
                                    args: vec![list(), list_index],
                                },
                            );
                            return Ok(te(
                                list_ty,
                                Expression::Body(Body {
                                    assignments: vec![list_assignment, combined_seed_assignment],
                                    value: Box::new(te(
                                        list_ty,
                                        Expression::Broadcast {
                                            scalars: vec![list_count_assignment],
                                            vectors: vec![indices_assignment],
                                            body: Box::new(element),
                                        },
                                    )),
                                }),
                            ));
                        }
                        _ => {}
                    },
                    // shuffle(list: T[], seed?: number) -> T[]
                    OpName::Shuffle { .. } => match &types[..] {
                        &[list_ty] | &[list_ty, Type::Number] if list_ty.is_list() => {
                            let mut args = args.into_iter();
                            let list = args.next().unwrap();
                            if let Some(seed) = args.next() {
                                combined_seed = combine(combined_seed, hash(seed));
                            }

                            let (count_op, index_op) = match list_ty.base() {
                                B::Number => (Op::CountNumber, Op::IndexNumberList),
                                B::Point2 => (Op::CountPoint2, Op::IndexPoint2List),
                                B::Point3 => (Op::CountPoint3, Op::IndexPoint3List),
                                B::Polygon => (Op::CountPolygon, Op::IndexPolygonList),
                                B::Color => (Op::CountColor, Op::IndexColorList),
                                B::Bool => (Op::CountBool, Op::IndexBoolList),
                                B::RandomSeed => return no_overload_err(types),
                                B::Empty => {
                                    return Ok(te(Type::EmptyList, Expression::List(vec![])));
                                }
                            };
                            let list_assignment = self.create_assignment(list);
                            let list = || te(list_ty, Expression::Identifier(list_assignment.id));
                            let list_count = te(
                                Type::Number,
                                Expression::Op {
                                    operation: count_op,
                                    args: vec![list()],
                                },
                            );

                            let permutation_assignment = self.create_assignment(te(
                                Type::NumberList,
                                Expression::Op {
                                    operation: Op::ShufflePerm,
                                    args: vec![combined_seed, list_count],
                                },
                            ));
                            let index = te(
                                Type::Number,
                                Expression::Identifier(permutation_assignment.id),
                            );
                            let element = te(
                                list_ty.as_single(),
                                Expression::Op {
                                    operation: index_op,
                                    args: vec![list(), index],
                                },
                            );
                            return Ok(te(
                                list_ty,
                                Expression::Body(Body {
                                    assignments: vec![list_assignment],
                                    value: Box::new(te(
                                        list_ty,
                                        Expression::Broadcast {
                                            scalars: vec![],
                                            vectors: vec![permutation_assignment],
                                            body: Box::new(element),
                                        },
                                    )),
                                }),
                            ));
                        }
                        _ => {}
                    },
                    _ => unreachable!(),
                }

                no_overload_err(types)
            }
            nr::Expression::Op { operation, args } => {
                use crate::op::OpName;

                match operation {
                    OpName::Fac => return Err(TypeError::Todo("factorial")),
                    OpName::Erf => return Err(TypeError::Todo("erf")),
                    _ => {}
                }

                let mut checked_args = self.check_expressions(args)?;
                match operation {
                    OpName::Join => {
                        let mut first_non_empty: Option<Type> = None;
                        let mut new_args = vec![];

                        for a in checked_args {
                            if a.ty == Type::EmptyList {
                                continue;
                            }
                            let ty = first_non_empty.get_or_insert(a.ty);
                            if ty.base() != a.ty.base() {
                                return Err(TypeError::JoinMismatch(*ty, a.ty));
                            }
                            new_args.push(a);
                        }

                        let Some(ty) = first_non_empty else {
                            assert_eq!(new_args, vec![]);
                            return empty_list(B::Empty);
                        };
                        return Ok(te(
                            Type::list_of(ty.base()),
                            Expression::Op {
                                operation: match ty.base() {
                                    B::Number => Op::JoinNumber,
                                    B::Point2 => Op::JoinPoint2,
                                    B::Point3 => Op::JoinPoint3,
                                    B::Polygon => Op::JoinPolygon,
                                    B::Color => Op::JoinColor,
                                    B::Bool => Op::JoinBool,
                                    B::RandomSeed => panic!("can't join() seeds"),
                                    B::Empty => unreachable!("empty list join early exit"),
                                },
                                args: new_args,
                            },
                        ));
                    }
                    OpName::Polygon => {
                        if checked_args.len() == 2
                            && let (Type::NumberList, Type::NumberList)
                            | (Type::NumberList, Type::Number)
                            | (Type::NumberList, Type::EmptyList)
                            | (Type::Number, Type::NumberList)
                            | (Type::Number, Type::EmptyList)
                            | (Type::EmptyList, Type::NumberList)
                            | (Type::EmptyList, Type::Number)
                            | (Type::EmptyList, Type::EmptyList) =
                                (checked_args[0].ty, checked_args[1].ty)
                        {
                            let [x, y] = checked_args.try_into().unwrap();
                            if x.ty == Type::EmptyList || y.ty == Type::EmptyList {
                                return Ok(te(
                                    Type::Polygon,
                                    Expression::Op {
                                        operation: Op::Polygon,
                                        args: vec![te(Type::Point2List, Expression::List(vec![]))],
                                    },
                                ));
                            } else {
                                let broadcast_x = x.ty.is_list();
                                let broadcast_y = y.ty.is_list();
                                let x = self.create_assignment(x);
                                let y = self.create_assignment(y);
                                let body = Box::new(te(
                                    Type::Point2,
                                    binary(
                                        Op::Point2,
                                        te(Type::Number, Expression::Identifier(x.id)),
                                        te(Type::Number, Expression::Identifier(y.id)),
                                    ),
                                ));
                                let (scalars, vectors) = match (broadcast_x, broadcast_y) {
                                    (true, true) => (vec![], vec![x, y]),
                                    (true, false) => (vec![y], vec![x]),
                                    (false, true) => (vec![x], vec![y]),
                                    (false, false) => unreachable!(),
                                };
                                return Ok(te(
                                    Type::Polygon,
                                    Expression::Op {
                                        operation: Op::Polygon,
                                        args: vec![te(
                                            Type::Point2List,
                                            Expression::Broadcast {
                                                scalars,
                                                vectors,
                                                body,
                                            },
                                        )],
                                    },
                                ));
                            }
                        } else if checked_args.is_empty()
                            || checked_args.len() == 1 && checked_args[0].ty == Type::EmptyList
                        {
                            return Ok(te(
                                Type::Polygon,
                                Expression::Op {
                                    operation: Op::Polygon,
                                    args: vec![te(Type::Point2List, Expression::List(vec![]))],
                                },
                            ));
                        }
                    }
                    // handle List[Bool] => Bool ? List : Empty
                    OpName::Index => {
                        let [a, b] = checked_args
                            .first_chunk()
                            .expect("Index should have two arguments");
                        if a.ty.is_list() && b.ty == Type::Bool {
                            let mut it = checked_args.into_iter();
                            let (Some(list), Some(test)) = (it.next(), it.next()) else {
                                unreachable!()
                            };
                            let ty = list.ty;
                            return Ok(te(
                                ty,
                                Expression::Piecewise {
                                    test: Box::new(test),
                                    consequent: Box::new(list),
                                    alternate: Box::new(te(ty, Expression::List(vec![]))),
                                },
                            ));
                        }
                    }
                    // canonicalize (Point, Number) order for MulNumberPoint
                    name if name.overloads().contains(&Op::MulNumberPoint2)
                        || name.overloads().contains(&Op::MulNumberPoint3) =>
                    {
                        if checked_args.len() == 2
                            && let Some([a, b]) = checked_args.first_chunk_mut()
                            && [B::Point2, B::Point3].contains(&a.ty.base())
                            && matches!(b.ty.base(), B::Number | B::Empty)
                        {
                            mem::swap(a, b);
                        }
                    }
                    _ => {}
                }

                // Narrow EmptyList to concrete types for functions that don't
                // map EmptyList to EmptyList
                match operation {
                    OpName::Index
                        if checked_args[0].ty == Type::EmptyList
                            && checked_args[1].ty.base() == B::Number =>
                    {
                        checked_args[0].ty = Type::NumberList;
                    }
                    OpName::All | OpName::Any
                        if checked_args.len() == 1 && checked_args[0].ty == Type::EmptyList =>
                    {
                        checked_args[0].ty = Type::BoolList;
                    }
                    OpName::Min
                    | OpName::Max
                    | OpName::Median
                    | OpName::Argmin
                    | OpName::Argmax
                    | OpName::Mean
                    | OpName::Count
                    | OpName::Total
                        if checked_args.len() == 1 && checked_args[0].ty == Type::EmptyList =>
                    {
                        checked_args[0].ty = Type::NumberList;
                    }
                    OpName::Repeat if checked_args.len() == 2 => {
                        if checked_args[1].ty == Type::EmptyList {
                            checked_args[1].ty = Type::NumberList;
                        }
                        if checked_args[0].ty == Type::EmptyList
                            && checked_args[1].ty != Type::NumberList
                        {
                            // Induce an error
                            checked_args[0].ty = Type::NumberList
                        }
                    }
                    _ => {}
                }
                let (
                    op,
                    SigSatisfies {
                        return_ty,
                        meta,
                        splat,
                    },
                ) = operation.overload_for(checked_args.iter().map(|v| v.ty))?;
                Ok(match meta {
                    // TODO: make it a runtime error if something like total([])=0 isn't handled
                    crate::op::SatisfyMeta::Empty => return empty_list(return_ty.base()),

                    crate::op::SatisfyMeta::NeedsBroadcast(..) => {
                        // we need a "function" because only drop glue can drop partially moved values
                        // (the compiler is not smart enough to see that we move the only Drop type out of meta)
                        let destructure_and_drop = {
                            #[inline]
                            move || {
                                let crate::op::SatisfyMeta::NeedsBroadcast(transform) = meta else {
                                    unreachable!()
                                };
                                (transform, splat)
                                // drop_glue(meta)
                            }
                        };
                        let (transform, splat) = destructure_and_drop();
                        let mut transform = transform.collect::<Vec<_>>().into_iter();

                        let mut inner_args = Vec::new();
                        let (vectors, scalars): (Vec<Assignment>, _) = checked_args
                            .into_iter()
                            .map(|expr| {
                                let a = self.create_assignment(expr);
                                inner_args
                                    .push(te(a.value.ty.as_single(), Expression::Identifier(a.id)));
                                a
                            })
                            .partition(|_| transform.next().expect("invalid transform iter"));
                        if splat {
                            inner_args =
                                vec![te(inner_args[0].ty.as_list(), Expression::List(inner_args))];
                        }
                        te(
                            return_ty,
                            Expression::Broadcast {
                                scalars,
                                vectors,
                                body: Box::new(te(
                                    return_ty.as_single(),
                                    Expression::Op {
                                        operation: op.expect("matched op should exist"),
                                        args: inner_args,
                                    },
                                )),
                            },
                        )
                    }
                    crate::op::SatisfyMeta::ExactMatch => {
                        drop(meta);
                        if splat {
                            checked_args = vec![te(
                                checked_args[0].ty.as_list(),
                                Expression::List(checked_args),
                            )];
                        }
                        te(
                            return_ty,
                            Expression::Op {
                                operation: op.expect("matched op should exist"),
                                args: checked_args,
                            },
                        )
                    }
                })
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq, Copy, Clone, From, Into, Hash)]
pub struct AssignmentIndex(usize);

fn update_max_id(id: Id, max: &mut Option<usize>) {
    if let Some(max) = max {
        *max = id.0.max(*max)
    } else {
        *max = Some(id.0)
    }
}

fn find_max_id_in_expressions(expressions: &[nr::Expression], max: &mut Option<usize>) {
    for expression in expressions {
        find_max_id_in_expression(expression, max);
    }
}

fn find_max_id_in_expression(expression: &nr::Expression, max: &mut Option<usize>) {
    match expression {
        nr::Expression::Number(_) => {}
        nr::Expression::Identifier(id) => update_max_id(*id, max),
        nr::Expression::Slider { value, slider } => {
            find_max_id_in_expression(value, max);
            for field in slider.fields() {
                find_max_id_in_expression(field, max);
            }
        }
        nr::Expression::List(list) => find_max_id_in_expressions(list, max),
        nr::Expression::ListRange {
            before_ellipsis,
            after_ellipsis,
        } => {
            find_max_id_in_expressions(before_ellipsis, max);
            find_max_id_in_expressions(after_ellipsis, max);
        }
        nr::Expression::Op { args, .. } => find_max_id_in_expressions(args, max),
        nr::Expression::Rng { seeds, args, .. } => {
            for seed in seeds {
                update_max_id(*seed, max);
            }
            find_max_id_in_expressions(args, max);
        }
        nr::Expression::ChainedComparison { operands, .. } => {
            find_max_id_in_expressions(operands, max)
        }
        nr::Expression::Piecewise {
            test,
            consequent,
            alternate,
        } => {
            find_max_id_in_expression(test, max);
            find_max_id_in_expression(consequent, max);
            if let Some(a) = alternate {
                find_max_id_in_expression(a, max);
            }
        }
        nr::Expression::SumProd {
            variable,
            lower_bound,
            upper_bound,
            body,
            ..
        } => {
            update_max_id(*variable, max);
            find_max_id_in_expression(lower_bound, max);
            find_max_id_in_expression(upper_bound, max);
            find_max_id(&body.assignments, max);
            find_max_id_in_expression(&body.value, max);
        }
        nr::Expression::For { body, lists, index } => {
            find_max_id(lists, max);
            find_max_id(&body.assignments, max);
            find_max_id_in_expression(&body.value, max);
            update_max_id(*index, max);
        }
    }
}

fn find_max_id(assignments: &[nr::Assignment], max: &mut Option<usize>) {
    for a in assignments {
        update_max_id(a.id, max);
        find_max_id_in_expression(&a.value, max);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeError {
    CannotCompareTypes(Type, Type),
    CannotCompareOperator(Type, ComparisonOperator),
    JoinMismatch(Type, Type),
    ListComprehensionNonListInput(String, Type),
    ListOfList(Type),
    MixedListElementTypes,
    NonArithmeticRange,
    PiecewiseConditionNotBool(Type),
    PiecewiseBranchMismatch(Type, Type),
    OpError(OpError),
    SliderFieldNotANumber(&'static str, Type),
    Todo(&'static str),
}

impl From<OpError> for TypeError {
    fn from(value: OpError) -> Self {
        TypeError::OpError(value)
    }
}

impl Display for ComparisonOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        f.write_char(match self {
            ComparisonOperator::Equal => '=',
            ComparisonOperator::NotEqual => '≠',
            ComparisonOperator::Less => '<',
            ComparisonOperator::LessEqual => '≤',
            ComparisonOperator::Greater => '>',
            ComparisonOperator::GreaterEqual => '≥',
        })
    }
}

impl Display for TypeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TypeError::CannotCompareTypes(a, b) => write!(f, "cannot compare {a} to {b}"),
            TypeError::CannotCompareOperator(ty, op) => {
                write!(f, "cannot compare {} using '{op}'", ty.plural())
            }
            TypeError::JoinMismatch(a, b) => write!(f, "cannot join {a} and {b}"),
            TypeError::ListComprehensionNonListInput(name, ty) => write!(
                f,
                "a definition on the right-hand side of 'for' must be a list, but '{name}' is {ty}"
            ),
            TypeError::ListOfList(ty) => write!(f, "cannot store {ty} in a list"),
            TypeError::MixedListElementTypes => {
                write!(f, "all elements of a list must have the same type")
            }
            TypeError::NonArithmeticRange => write!(f, "ranges must be arithmetic sequences"),
            TypeError::PiecewiseConditionNotBool(ty) => {
                write!(f, "piecewise condition must be {}, not {ty}", Type::Bool)
            }
            TypeError::PiecewiseBranchMismatch(a, b) => write!(
                f,
                "cannot use {a} and {b} as the branches in a piecewise, every branch must have the same type"
            ),
            TypeError::OpError(e) => std::fmt::Display::fmt(e, f),
            TypeError::SliderFieldNotANumber(field, ty) => {
                write!(f, "slider {field} must be {}, not {ty}", Type::Number)
            }
            TypeError::Todo(feature) => write!(f, "todo: {feature} not implemented yet"),
        }
    }
}

pub fn type_check(
    assignments: &[nr::Assignment],
    freevars: &HashMap<String, Id>,
    builtin_constants: impl IntoIterator<Item = (Id, Type)>,
) -> (Vec<Assignment>, HashMap<Id, Result<Type, TypeError>>) {
    let mut tc = TypeChecker::default();

    let mut max_id = None;
    for (id, ty) in freevars
        .values()
        .map(|&id| (id, Type::Number))
        .chain(builtin_constants)
    {
        update_max_id(id, &mut max_id);
        tc.insert_computed_type(id, Ok(ty));
    }
    find_max_id(assignments, &mut max_id);
    tc.id_counter = max_id.map_or(0, |max_id| max_id + 1);

    let mut tc_assignments = vec![];
    for a in assignments {
        let checked = tc.check_expression(&a.value);
        tc.insert_computed_type(a.id, checked.as_ref().map(|te| te.ty).map_err(Clone::clone));
        if let Ok(value) = checked {
            tc_assignments.push(Assignment {
                id: a.id,
                name: a.name.clone(),
                value,
            });
        }
    }
    (tc_assignments, tc.computed_types)
}

#[cfg(test)]
mod tests {
    use crate::op::OpName;

    use super::{
        Assignment as As,
        Expression::{Identifier as Ident, Number as Num},
        nr::{
            Assignment as NAs,
            Expression::{Identifier as NId, Number as NNum, Op as NOp},
        },
        *,
    };

    use pretty_assertions::assert_eq;

    fn num(e: Expression) -> TypedExpression {
        te(Type::Number, e)
    }

    fn pt(e: Expression) -> TypedExpression {
        te(Type::Point2, e)
    }

    #[test]
    fn shrimple() {
        assert_eq!(
            type_check(
                &[
                    NAs {
                        id: Id(0),
                        name: "a".into(),
                        value: NNum(5.0)
                    },
                    NAs {
                        id: Id(2),
                        name: "b".into(),
                        value: NOp {
                            operation: OpName::Point,
                            args: vec![NNum(3.0), NNum(2.0)]
                        }
                    },
                    NAs {
                        id: Id(3),
                        name: "c".into(),
                        value: NOp {
                            operation: OpName::Dot,
                            args: vec![NId(Id(2)), NId(Id(0))]
                        }
                    },
                    NAs {
                        id: Id(88),
                        name: "d".into(),
                        value: NOp {
                            operation: OpName::Add,
                            args: vec![NId(Id(2)), NId(Id(0))]
                        }
                    },
                    NAs {
                        id: Id(89),
                        name: "e".into(),
                        value: NId(Id(88))
                    },
                    NAs {
                        id: Id(999),
                        name: "f".into(),
                        value: NNum(9.0)
                    }
                ],
                &HashMap::from([]),
                []
            ),
            (
                vec![
                    As {
                        id: Id(0),
                        name: "a".into(),
                        value: num(Num(5.0))
                    },
                    As {
                        id: Id(2),
                        name: "b".into(),
                        value: pt(binary(Op::Point2, num(Num(3.0)), num(Num(2.0))))
                    },
                    As {
                        id: Id(3),
                        name: "c".into(),
                        value: pt(binary(
                            Op::MulNumberPoint2,
                            num(Ident(Id(0))),
                            pt(Ident(Id(2)))
                        ))
                    },
                    As {
                        id: Id(999),
                        name: "f".into(),
                        value: num(Num(9.0))
                    }
                ],
                HashMap::from([
                    (Id(0), Ok(Type::Number)),
                    (Id(2), Ok(Type::Point2)),
                    (Id(3), Ok(Type::Point2)),
                    (
                        Id(88),
                        Err(TypeError::OpError(OpError::NoOverload(
                            OpName::Add,
                            vec![Type::Point2, Type::Number]
                        )))
                    ),
                    (
                        Id(89),
                        Err(TypeError::OpError(OpError::NoOverload(
                            OpName::Add,
                            vec![Type::Point2, Type::Number]
                        )))
                    ),
                    (Id(999), Ok(Type::Number)),
                ])
            )
        );
    }
}
