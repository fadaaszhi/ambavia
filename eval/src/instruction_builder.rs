use std::{collections::HashMap, iter::zip};

use parse::name_resolver::Id;

use crate::vm::{
    Instruction::{self, *},
    VarIndex,
};

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum BaseType {
    Number,
    Point2,
    Point3,
    Polygon,
    Color,
    Bool,
    U64,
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
    U64,
    U64List,
}

impl Type {
    fn size(&self) -> usize {
        match self {
            Type::Number
            | Type::NumberList
            | Type::Point2List
            | Type::Point3List
            | Type::Polygon
            | Type::PolygonList
            | Type::ColorList
            | Type::Bool
            | Type::BoolList
            | Type::U64
            | Type::U64List => 1,
            Type::Point2 => 2,
            Type::Point3 => 3,
            Type::Color => 3,
        }
    }

    fn base(&self) -> BaseType {
        match self {
            Type::Number | Type::NumberList => BaseType::Number,
            Type::Point2 | Type::Point2List => BaseType::Point2,
            Type::Point3 | Type::Point3List => BaseType::Point3,
            Type::Polygon | Type::PolygonList => BaseType::Polygon,
            Type::Color | Type::ColorList => BaseType::Color,
            Type::Bool | Type::BoolList => BaseType::Bool,
            Type::U64 | Type::U64List => BaseType::U64,
        }
    }

    fn list_of(base: BaseType) -> Type {
        match base {
            BaseType::Number => Type::NumberList,
            BaseType::Point2 => Type::Point2List,
            BaseType::Point3 => Type::Point3List,
            BaseType::Polygon => Type::PolygonList,
            BaseType::Color => Type::ColorList,
            BaseType::Bool => Type::BoolList,
            BaseType::U64 => Type::U64List,
        }
    }

    fn single(base: BaseType) -> Type {
        match base {
            BaseType::Number => Type::Number,
            BaseType::Point2 => Type::Point2,
            BaseType::Point3 => Type::Point3,
            BaseType::Polygon => Type::Polygon,
            BaseType::Color => Type::Color,
            BaseType::Bool => Type::Bool,
            BaseType::U64 => Type::U64,
        }
    }

    fn is_list(&self) -> bool {
        matches!(
            self,
            Type::NumberList
                | Type::Point2List
                | Type::Point3List
                | Type::PolygonList
                | Type::ColorList
                | Type::BoolList
                | Type::U64List
        )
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
            Type::U64 => "a u64",
            Type::U64List => "a list of u64s",
        })
    }
}

#[derive(Debug, PartialEq)]
pub struct Value {
    name: usize,
    index: usize,
    ty: Type,
}

impl Value {
    fn clone_private(&self) -> Value {
        Value {
            name: self.name,
            index: self.index,
            ty: self.ty,
        }
    }
}

pub struct JumpHandle {
    index: usize,
    stack: Vec<Value>,
    ctx: Vec<Value>,
}

pub struct Label {
    index: usize,
    stack: Vec<Value>,
}

#[derive(Default)]
pub struct InstructionBuilder {
    instructions: Vec<Instruction>,
    value_counter: usize,
    stack: Vec<Value>,
    var_counter: usize,
    vars: HashMap<Id, (Option<Type>, VarIndex)>,
}

impl InstructionBuilder {
    fn create_and_push_value(&mut self, ty: Type) -> Value {
        let name = self.value_counter;
        self.value_counter += 1;
        let index = self.stack.len();
        self.stack.push(Value { name, index, ty });
        Value { name, index, ty }
    }

    fn assert_exists(&self, v: &Value, ty: Type) {
        assert_eq!(v.ty, ty);
        assert_eq!(self.stack.get(v.index), Some(v));
    }

    fn assert_pop(&mut self, v: Value, ty: Type) {
        assert_eq!(v.ty, ty);
        assert_eq!(self.stack.pop(), Some(v));
    }

    fn position_from_top(&self, v: &Value) -> usize {
        self.assert_exists(v, v.ty);
        self.stack[v.index..].iter().map(|a| a.ty.size()).sum()
    }

    fn clone_stack(&self) -> Vec<Value> {
        self.stack.iter().map(|v| v.clone_private()).collect()
    }

    pub fn load_const(&mut self, x: f64) -> Value {
        self.instructions.push(LoadConst(x));
        self.create_and_push_value(Type::Number)
    }

    pub fn load_const_u64(&mut self, x: u64) -> Value {
        self.instructions.push(LoadConstU64(x));
        self.create_and_push_value(Type::U64)
    }

    pub fn hash(&mut self, v: Value, initial: u64) -> Value {
        let ty = v.ty;
        self.assert_pop(v, ty);
        self.instructions.push(match ty.size() {
            1 => Hash { initial },
            2 => Hash2 { initial },
            3 => Hash3 { initial },
            _ => unreachable!(),
        });
        self.create_and_push_value(Type::U64)
    }

    pub fn instr1(&mut self, instr: Instruction, a: Value) -> Value {
        let (a_type, return_type) = match instr {
            Neg | Sqrt | Ln | Exp | Erf | Sin | Cos | Tan | Sec | Csc | Cot | Sinh | Cosh
            | Tanh | Sech | Csch | Coth | Asin | Acos | Atan | Asec | Acsc | Acot | Asinh
            | Acosh | Atanh | Asech | Acsch | Acoth | Abs | Sgn | Round | Floor | Ceil => {
                (Type::Number, Type::Number)
            }
            Neg2 => (Type::Point2, Type::Point2),
            Neg3 => (Type::Point3, Type::Point3),
            Point2X | Point2Y | Hypot2 | Arg => (Type::Point2, Type::Number),
            Point3X | Point3Y | Point3Z | Hypot3 => (Type::Point3, Type::Number),
            ColorR | ColorG | ColorB => (Type::Color, Type::Number),
            All | Any => (Type::BoolList, Type::Bool),
            Min | Max | Median | Argmin | Argmax | Total | Mean | Count => {
                (Type::NumberList, Type::Number)
            }
            Total2 | Mean2 => (Type::Point2List, Type::Point2),
            Total3 | Mean3 => (Type::Point3List, Type::Point3),
            Count2 => (Type::Point2List, Type::Number),
            Count3 => (Type::Point3List, Type::Number),
            CountPolygonList => (Type::PolygonList, Type::Number),
            CountColorList => (Type::ColorList, Type::Number),
            CountBoolList => (Type::BoolList, Type::Number),
            Unique | UniquePerm | Sort | SortPerm => (Type::NumberList, Type::NumberList),
            Unique2 => (Type::Point2List, Type::Point2List),
            Unique3 => (Type::Point3List, Type::Point3List),
            UniquePolygon => (Type::PolygonList, Type::PolygonList),
            UniqueColor => (Type::ColorList, Type::ColorList),
            UniqueBool => (Type::BoolList, Type::BoolList),
            UniquePerm2 => (Type::Point2List, Type::NumberList),
            UniquePerm3 => (Type::Point3List, Type::NumberList),
            UniquePermPolygon => (Type::PolygonList, Type::NumberList),
            UniquePermColor => (Type::ColorList, Type::NumberList),
            UniquePermBool => (Type::BoolList, Type::NumberList),
            Polygon => (Type::Point2List, Type::Polygon),
            Vertices => (Type::Polygon, Type::Point2List),
            Rgb | Hsv => (Type::Point3, Type::Color),
            Random => (Type::U64, Type::Number),
            _ => panic!("instruction '{instr:?}' not unary"),
        };
        self.assert_pop(a, a_type);

        if instr != Polygon {
            self.instructions.push(instr);
        }

        self.create_and_push_value(return_type)
    }

    pub fn instr2(&mut self, instr: Instruction, a: Value, b: Value) -> Value {
        let (a_type, b_type, return_type) = match instr {
            Add | Sub | Mul | Div | Pow | Atan2 | RoundWithPrecision | Mod => {
                (Type::Number, Type::Number, Type::Number)
            }
            Equal | NotEqual | LessThan | LessThanEqual | GreaterThan | GreaterThanEqual => {
                (Type::Number, Type::Number, Type::Bool)
            }
            Equal2 | NotEqual2 => (Type::Point2, Type::Point2, Type::Bool),
            Equal3 | NotEqual3 => (Type::Point3, Type::Point3, Type::Bool),
            EqualPolygon | NotEqualPolygon => (Type::Polygon, Type::Polygon, Type::Bool),
            EqualColor | NotEqualColor => (Type::Color, Type::Color, Type::Bool),
            EqualBool | NotEqualBool => (Type::Bool, Type::Bool, Type::Bool),
            And | Or => (Type::Bool, Type::Bool, Type::Bool),
            Add2 | Sub2 | Midpoint2 => (Type::Point2, Type::Point2, Type::Point2),
            Add3 | Sub3 | Midpoint3 | Cross => (Type::Point3, Type::Point3, Type::Point3),
            Mul1_2 => (Type::Number, Type::Point2, Type::Point2),
            Mul1_3 => (Type::Number, Type::Point3, Type::Point3),
            Div2_1 => (Type::Point2, Type::Number, Type::Point2),
            Div3_1 => (Type::Point3, Type::Number, Type::Point3),
            Dot2 | Distance2 => (Type::Point2, Type::Point2, Type::Number),
            Dot3 | Distance3 => (Type::Point3, Type::Point3, Type::Number),
            Point2 => (Type::Number, Type::Number, Type::Point2),
            SortKey => (Type::NumberList, Type::NumberList, Type::NumberList),
            SortKey2 => (Type::Point2List, Type::NumberList, Type::Point2List),
            SortKey3 => (Type::Point3List, Type::NumberList, Type::Point3List),
            SortKeyPolygon => (Type::PolygonList, Type::NumberList, Type::PolygonList),
            SortKeyColor => (Type::ColorList, Type::NumberList, Type::ColorList),
            SortKeyBool => (Type::BoolList, Type::NumberList, Type::BoolList),
            Push => (Type::NumberList, Type::Number, Type::NumberList),
            Push2 => (Type::Point2List, Type::Point2, Type::Point2List),
            Push3 => (Type::Point3List, Type::Point3, Type::Point3List),
            PushPolygon => (Type::PolygonList, Type::Polygon, Type::PolygonList),
            PushColor => (Type::ColorList, Type::Color, Type::ColorList),
            PushBool => (Type::BoolList, Type::Bool, Type::BoolList),
            Concat => (Type::NumberList, Type::NumberList, Type::NumberList),
            Concat2 => (Type::Point2List, Type::Point2List, Type::Point2List),
            Concat3 => (Type::Point3List, Type::Point3List, Type::Point3List),
            ConcatPolygon => (Type::PolygonList, Type::PolygonList, Type::PolygonList),
            ConcatColor => (Type::ColorList, Type::ColorList, Type::ColorList),
            ConcatBool => (Type::BoolList, Type::BoolList, Type::BoolList),
            MinInternal => (Type::Number, Type::Number, Type::Number),
            Index => (Type::NumberList, Type::Number, Type::Number),
            Index2 => (Type::Point2List, Type::Number, Type::Point2),
            Index3 => (Type::Point3List, Type::Number, Type::Point3),
            IndexPolygonList => (Type::PolygonList, Type::Number, Type::Polygon),
            IndexColorList => (Type::ColorList, Type::Number, Type::Color),
            IndexBoolList => (Type::BoolList, Type::Number, Type::Bool),
            Repeat => (Type::Number, Type::Number, Type::NumberList),
            Repeat2 => (Type::Point2, Type::Number, Type::Point2List),
            Repeat3 => (Type::Point3, Type::Number, Type::Point3List),
            RepeatPolygon => (Type::Polygon, Type::Number, Type::PolygonList),
            RepeatColor => (Type::Color, Type::Number, Type::ColorList),
            RepeatBool => (Type::Bool, Type::Number, Type::BoolList),
            RepeatList => (Type::NumberList, Type::NumberList, Type::NumberList),
            Repeat2List => (Type::Point2List, Type::NumberList, Type::Point2List),
            Repeat3List => (Type::Point3List, Type::NumberList, Type::Point3List),
            RepeatPolygonList => (Type::PolygonList, Type::NumberList, Type::PolygonList),
            RepeatColorList => (Type::ColorList, Type::NumberList, Type::ColorList),
            RepeatBoolList => (Type::BoolList, Type::NumberList, Type::BoolList),
            ShufflePerm => (Type::U64, Type::Number, Type::NumberList),
            CombineSeeds => (Type::U64, Type::U64, Type::U64),
            _ => panic!("instruction '{instr:?}' not binary"),
        };
        self.assert_pop(b, b_type);
        self.assert_pop(a, a_type);

        if instr != Point2 {
            self.instructions.push(instr);
        }

        self.create_and_push_value(return_type)
    }

    pub fn instr3(&mut self, instr: Instruction, a: Value, b: Value, c: Value) -> Value {
        let (a_type, b_type, c_type, return_type) = match instr {
            Point3 => (Type::Number, Type::Number, Type::Number, Type::Point3),
            Rgb | Hsv => (Type::Number, Type::Number, Type::Number, Type::Color),
            _ => panic!("instruction '{instr:?}' not ternary"),
        };
        self.assert_pop(c, c_type);
        self.assert_pop(b, b_type);
        self.assert_pop(a, a_type);

        if instr != Point3 {
            self.instructions.push(instr);
        }

        self.create_and_push_value(return_type)
    }

    pub fn instr4(&mut self, instr: Instruction, a: Value, b: Value, c: Value, d: Value) -> Value {
        let (a_type, b_type, c_type, d_type, return_type) = match instr {
            Slider => (
                Type::Number,
                Type::Number,
                Type::Number,
                Type::Number,
                Type::Number,
            ),
            _ => panic!("instruction '{instr:?}' not 4-ary"),
        };
        self.assert_pop(d, d_type);
        self.assert_pop(c, c_type);
        self.assert_pop(b, b_type);
        self.assert_pop(a, a_type);
        self.instructions.push(instr);
        self.create_and_push_value(return_type)
    }

    pub fn instr2_in_place(&mut self, instr: Instruction, a: &Value, b: Value) {
        let c = self.instr2(instr, a.clone_private(), b);
        assert_eq!(c.ty, a.ty);
        self.stack[c.index].name = a.name;
    }

    pub fn unchecked_index(&mut self, list: &Value, index: Value) -> Value {
        let base = list.ty.base();
        self.assert_exists(list, list.ty);
        assert!(list.ty.is_list());
        self.assert_pop(index, Type::Number);
        self.instructions.push(match base {
            BaseType::Number | BaseType::Bool => UncheckedIndex,
            BaseType::Point2 => UncheckedIndex2,
            BaseType::Point3 => UncheckedIndex3,
            BaseType::Polygon => UncheckedIndexPolygonList,
            BaseType::Color => UncheckedIndex3,
            BaseType::U64 => UncheckedIndexU64,
        }(self.position_from_top(list)));
        self.create_and_push_value(Type::single(base))
    }

    pub fn build_list(&mut self, base: BaseType, list: Vec<Value>) -> Value {
        let n = list.len();
        for v in list.into_iter().rev() {
            self.assert_pop(v, Type::single(base));
        }
        self.instructions.push(match base {
            BaseType::Number | BaseType::Bool => BuildList(n),
            BaseType::Point2 => BuildList(2 * n),
            BaseType::Point3 => BuildList(3 * n),
            BaseType::Polygon => BuildPolygonList(n),
            BaseType::Color => BuildList(3 * n),
            BaseType::U64 => BuildU64List(n),
        });
        self.create_and_push_value(Type::list_of(base))
    }

    pub fn build_list_range(
        &mut self,
        before_ellipsis: Vec<Value>,
        after_ellipsis: Vec<Value>,
    ) -> Value {
        assert!(!after_ellipsis.is_empty());
        let n_before_ellipsis = before_ellipsis.len() as u32;
        let n_after_ellipsis = after_ellipsis.len() as u32;
        for v in after_ellipsis.into_iter().rev() {
            self.assert_pop(v, Type::Number);
        }
        for v in before_ellipsis.into_iter().rev() {
            self.assert_pop(v, Type::Number);
        }
        self.instructions.push(BuildListRange {
            n_before_ellipsis,
            n_after_ellipsis,
        });
        self.create_and_push_value(Type::NumberList)
    }

    pub fn append(&mut self, list: &Value, v: Value) {
        let base = list.ty.base();
        self.assert_exists(list, list.ty);
        assert!(list.ty.is_list());
        self.assert_pop(v, Type::single(base));
        self.instructions.push(match base {
            BaseType::Number | BaseType::Bool => Append,
            BaseType::Point2 => Append2,
            BaseType::Point3 => Append3,
            BaseType::Polygon => AppendPolygonList,
            BaseType::Color => Append3,
            BaseType::U64 => AppendU64,
        }(self.position_from_top(list)));
    }

    pub fn store(&mut self, name: Id, v: Value) {
        let ty = v.ty;
        self.assert_pop(v, ty);
        let index = if let Some((var_ty, index)) = self.vars.get_mut(&name) {
            *var_ty = Some(ty);
            *index
        } else {
            let index = VarIndex(self.var_counter);
            self.var_counter += 3;
            self.vars.insert(name, (Some(ty), index));
            index
        };
        self.instructions.push(match ty.size() {
            1 => Store,
            2 => Store2,
            3 => Store3,
            _ => unreachable!(),
        }(index));
    }

    pub fn load(&mut self, name: Id) -> Value {
        let (ty, index) = self
            .vars
            .get(&name)
            .unwrap_or_else(|| panic!("{name:?} was never stored to"));
        let ty = ty.unwrap_or_else(|| panic!("{name:?} was stored to but later undefined"));
        self.instructions.push(match ty.size() {
            1 => Load,
            2 => Load2,
            3 => Load3,
            _ => unreachable!(),
        }(*index));
        self.create_and_push_value(ty)
    }

    pub fn load_store(&mut self, name: Id, v: Value) -> Value {
        let store_ty = v.ty;
        self.assert_pop(v, store_ty);
        let (ty, index) = self
            .vars
            .get_mut(&name)
            .unwrap_or_else(|| panic!("{name:?} was never stored to"));
        let load_ty = ty.unwrap_or_else(|| panic!("{name:?} was stored to but later undefined"));
        *ty = Some(store_ty);
        self.instructions
            .push(match (load_ty.size(), store_ty.size()) {
                (1, 1) => LoadStore,
                (1, 2) => Load1Store2,
                (2, 1) => Load2Store1,
                (2, 2) => Load2Store2,
                (3, 1..=3) | (1 | 2, 3) => unimplemented!(),
                _ => unreachable!(),
            }(*index));
        self.create_and_push_value(load_ty)
    }

    pub fn define(&mut self, name: Id, ty: Type) {
        if let Some((var_ty, _)) = self.vars.get_mut(&name) {
            *var_ty = Some(ty);
        } else {
            let index = VarIndex(self.var_counter);
            self.var_counter += 3;
            self.vars.insert(name, (Some(ty), index));
        }
    }

    pub fn undefine(&mut self, name: Id) {
        let (ty, _) = self
            .vars
            .get_mut(&name)
            .unwrap_or_else(|| panic!("{name:?} was never stored to"));
        if ty.is_none() {
            panic!("{name:?} was stored to but later undefined");
        }
        *ty = None;
    }

    #[cfg(test)]
    fn defined_vars_and_types(&self) -> HashMap<Id, (Type, VarIndex)> {
        self.vars
            .iter()
            .filter_map(|(k, (t, i))| t.map(|t| (*k, (t, *i))))
            .collect()
    }

    pub fn defined_vars(&self) -> HashMap<Id, VarIndex> {
        self.vars
            .iter()
            .filter_map(|(k, (t, i))| t.map(|_| (*k, *i)))
            .collect()
    }

    pub fn jump_if_false(&mut self, test: Value) -> JumpHandle {
        self.assert_pop(test, Type::Bool);
        let handle = JumpHandle {
            index: self.instructions.len(),
            stack: self.clone_stack(),
            ctx: vec![],
        };
        self.instructions.push(JumpIfFalse(!0));
        handle
    }

    pub fn jump(&mut self, ctx: Vec<Value>) -> JumpHandle {
        for v in ctx.iter().rev() {
            self.assert_pop(v.clone_private(), v.ty);
        }
        let handle = JumpHandle {
            index: self.instructions.len(),
            stack: self.clone_stack(),
            ctx,
        };
        self.instructions.push(Jump(!0));
        handle
    }

    pub fn label(&self) -> Label {
        Label {
            index: self.instructions.len(),
            stack: self.clone_stack(),
        }
    }

    pub fn set_jump_label(&mut self, jump: JumpHandle, label: &Label) {
        assert_eq!(
            jump.stack.iter().map(|v| v.name).collect::<Vec<_>>(),
            label.stack[0..jump.stack.len()]
                .iter()
                .map(|v| v.name)
                .collect::<Vec<_>>()
        );
        assert_eq!(jump.ctx.len(), label.stack.len() - jump.stack.len());
        for (j, l) in zip(&jump.ctx, &label.stack[jump.stack.len()..]) {
            assert_eq!((j.index, j.ty), (l.index, l.ty));
        }
        match &mut self.instructions[jump.index] {
            Jump(i) | JumpIfFalse(i) => *i = label.index,
            other => panic!("expected jump handle to point to jump instruction, found {other:?}"),
        }
    }

    pub fn copy(&mut self, v: &Value) -> Value {
        self.assert_exists(v, v.ty);
        let position = self.position_from_top(v);
        for _ in 0..v.ty.size() {
            self.instructions.push(Copy(position));
        }
        self.create_and_push_value(v.ty)
    }

    pub fn pop(&mut self, v: Value) {
        let ty = v.ty;
        self.instructions.push(Pop(ty.size()));
        self.assert_pop(v, ty);
    }

    pub fn count_specific(&mut self, list: &Value) -> Value {
        self.assert_exists(list, list.ty);
        assert!(list.ty.is_list());
        self.instructions.push(match list.ty.base() {
            BaseType::Number | BaseType::Bool => CountSpecific,
            BaseType::Point2 => CountSpecific2,
            BaseType::Point3 => CountSpecific3,
            BaseType::Polygon => CountSpecificPolygonList,
            BaseType::Color => CountSpecific3,
            BaseType::U64 => CountSpecificU64,
        }(self.position_from_top(list)));
        self.create_and_push_value(Type::Number)
    }

    pub fn swap(&mut self, a: &mut Value, b: &mut Value) {
        assert_eq!(a.ty.size(), b.ty.size());
        self.assert_exists(a, a.ty);
        self.assert_exists(b, b.ty);
        assert_eq!(a.index, self.stack.len() - 1);
        self.instructions.push(match a.ty.size() {
            1 => Swap,
            2 => Swap2,
            3 => Swap3,
            s => unreachable!("size {s}"),
        }(self.position_from_top(b)));
        std::mem::swap(&mut a.index, &mut b.index);
        self.stack[a.index] = a.clone_private();
        self.stack[b.index] = b.clone_private();
    }

    pub fn swap_pop<P>(&mut self, s: &mut Value, p: P)
    where
        P: AsRef<[Value]> + IntoIterator<Item = Value>,
        P::IntoIter: DoubleEndedIterator,
    {
        let p_size = p.as_ref().iter().map(|v| v.ty.size()).sum();
        self.instructions.push(match s.ty.size() {
            1 => Swap,
            2 => Swap2,
            3 => Swap3,
            _ => unreachable!(),
        }(s.ty.size() + p_size));
        self.instructions.push(Pop(p_size));

        self.assert_pop(s.clone_private(), s.ty);
        for v in p.into_iter().rev() {
            let ty = v.ty;
            self.assert_pop(v, ty);
        }

        s.index = self.stack.len();
        self.stack.push(s.clone_private());
    }

    pub fn clear_instructions(&mut self) -> Vec<Instruction> {
        for instruction in &self.instructions {
            match instruction {
                Jump(i) | JumpIfFalse(i) => {
                    assert!(*i <= self.instructions.len(), "unset jump label")
                }
                _ => {}
            }
        }
        assert_eq!(self.stack, []);
        std::mem::take(&mut self.instructions)
    }

    pub fn finish(self) -> Vec<Instruction> {
        for instruction in &self.instructions {
            match instruction {
                Jump(i) | JumpIfFalse(i) => {
                    assert!(*i <= self.instructions.len(), "unset jump label")
                }
                _ => {}
            }
        }
        self.instructions
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn load_const() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        assert_eq!(
            a,
            Value {
                name: 0,
                index: 0,
                ty: Type::Number
            }
        );
        assert_eq!(ib.finish(), [LoadConst(5.0)]);
    }

    #[test]
    fn add() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        assert_eq!(
            a,
            Value {
                name: 0,
                index: 0,
                ty: Type::Number
            }
        );
        let b = ib.load_const(7.0);
        assert_eq!(
            b,
            Value {
                name: 1,
                index: 1,
                ty: Type::Number
            }
        );
        let c = ib.instr2(Add, a, b);
        assert_eq!(
            c,
            Value {
                name: 2,
                index: 0,
                ty: Type::Number
            }
        );
        assert_eq!(ib.stack, [c]);
        assert_eq!(ib.finish(), [LoadConst(5.0), LoadConst(7.0), Add]);
    }

    fn assert_panics<F, R>(f: F)
    where
        F: FnOnce() -> R + std::panic::UnwindSafe,
        R: std::fmt::Debug,
    {
        let r = std::panic::catch_unwind(f);

        if let Ok(x) = r {
            panic!("assertion failed: function didn't panic, returned {x:?}");
        }
    }

    #[test]
    fn error_add_wrong_order() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        let b = ib.load_const(7.0);
        assert_panics(move || ib.instr2(Add, b, a));
    }

    #[test]
    fn error_add_wrong_value() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        let b = ib.load_const(7.0);
        let _ = ib.load_const(7.0);
        assert_panics(move || ib.instr2(Add, a, b));
    }

    #[test]
    fn point() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        let b = ib.load_const(7.0);
        let c = ib.instr2(Point2, a, b);
        assert_eq!(ib.stack, [c]);
        assert_eq!(ib.finish(), [LoadConst(5.0), LoadConst(7.0)]);
    }

    #[test]
    fn error_point_wrong_type() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        let b = ib.load_const(7.0);
        let c = ib.instr2(Point2, a, b);
        let d = ib.load_const(7.0);
        assert_panics(move || ib.instr2(Point2, c, d));
    }

    #[test]
    fn error_add_point_number() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        let b = ib.load_const(7.0);
        let c = ib.instr2(Point2, a, b);
        let d = ib.load_const(7.0);
        assert_panics(move || ib.instr2(Add, c, d));
    }

    #[test]
    fn add2() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.instr2(Point2, a, b);
        let d = ib.load_const(3.0);
        let e = ib.load_const(4.0);
        let f = ib.instr2(Point2, d, e);
        let g = ib.instr2(Add2, c, f);
        assert_eq!(ib.stack, [g]);
        assert_eq!(
            ib.finish(),
            [
                LoadConst(1.0),
                LoadConst(2.0),
                LoadConst(3.0),
                LoadConst(4.0),
                Add2,
            ]
        );
    }

    #[test]
    fn index() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.build_list_range(vec![a], vec![b]);
        assert_eq!(
            c,
            Value {
                name: 2,
                index: 0,
                ty: Type::NumberList
            }
        );
        let d = ib.load_const(3.0);
        let e = ib.instr2(Index, c, d);
        assert_eq!(
            e,
            Value {
                name: 4,
                index: 0,
                ty: Type::Number
            }
        );
        assert_eq!(ib.stack, [e]);
        assert_eq!(
            ib.finish(),
            [
                LoadConst(1.0),
                LoadConst(2.0),
                BuildListRange {
                    n_before_ellipsis: 1,
                    n_after_ellipsis: 1
                },
                LoadConst(3.0),
                Index,
            ]
        );
    }

    #[test]
    fn error_index() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.build_list_range(vec![a], vec![b]);
        let d = ib.load_const(3.0);
        let _ = ib.load_const(5.0);
        assert_panics(move || ib.instr2(Index, c, d));
    }

    #[test]
    fn unchecked_index() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.build_list_range(vec![a], vec![b]);
        let d = ib.load_const(3.0);
        let e = ib.load_const(4.0);
        let de = ib.instr2(Point2, d, e);
        let f = ib.load_const(5.0);
        let g = ib.unchecked_index(&c, f);
        assert_eq!(
            g,
            Value {
                name: 7,
                index: 2,
                ty: Type::Number,
            }
        );
        assert_eq!(ib.stack, [c, de, g]);
        assert_eq!(
            ib.finish(),
            [
                LoadConst(1.0),
                LoadConst(2.0),
                BuildListRange {
                    n_before_ellipsis: 1,
                    n_after_ellipsis: 1
                },
                LoadConst(3.0),
                LoadConst(4.0),
                LoadConst(5.0),
                UncheckedIndex(3)
            ]
        );
    }

    #[test]
    fn error_unchecked_index() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let _c = ib.build_list_range(vec![a], vec![b]);
        let d = ib.load_const(3.0);
        let e = ib.load_const(4.0);
        let de = ib.instr2(Point2, d, e);
        let f = ib.load_const(5.0);
        assert_panics(move || ib.unchecked_index(&de, f));
    }

    #[test]
    fn build_number_list() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let d = ib.build_list(BaseType::Number, vec![a, b, c]);
        assert_eq!(
            d,
            Value {
                name: 3,
                index: 0,
                ty: Type::NumberList
            }
        );
        assert_eq!(
            ib.finish(),
            [LoadConst(1.0), LoadConst(2.0), LoadConst(3.0), BuildList(3)]
        );
    }

    #[test]
    fn build_point_list() {
        let mut ib = InstructionBuilder::default();
        let _a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let d = ib.instr2(Point2, b, c);
        let e = ib.load_const(4.0);
        let f = ib.load_const(5.0);
        let g = ib.instr2(Point2, e, f);
        let h = ib.build_list(BaseType::Point2, vec![d, g]);
        assert_eq!(
            h,
            Value {
                name: 7,
                index: 1,
                ty: Type::Point2List
            }
        );
        assert_eq!(
            ib.finish(),
            [
                LoadConst(1.0),
                LoadConst(2.0),
                LoadConst(3.0),
                LoadConst(4.0),
                LoadConst(5.0),
                BuildList(4)
            ]
        );
    }

    #[test]
    fn error_build_list() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let _b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        assert_panics(move || ib.build_list(BaseType::Number, vec![a, c]));

        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let d = ib.instr2(Point2, b, c);
        assert_panics(move || ib.build_list(BaseType::Number, vec![a, d]));
    }

    #[test]
    fn append() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.instr2(Point2, a, b);
        let d = ib.build_list(BaseType::Number, vec![]);
        let e = ib.build_list(BaseType::Point2, vec![]);
        let f = ib.load_const(3.0);
        let g = ib.load_const(4.0);
        let h = ib.instr2(Point2, f, g);
        let i = ib.load_const(5.0);
        let j = ib.load_const(6.0);
        ib.append(&d, j);
        ib.append(&d, i);
        ib.append(&e, h);
        assert_eq!(ib.stack, [c, d, e]);
        assert_eq!(
            ib.finish(),
            [
                LoadConst(1.0),
                LoadConst(2.0),
                BuildList(0),
                BuildList(0),
                LoadConst(3.0),
                LoadConst(4.0),
                LoadConst(5.0),
                LoadConst(6.0),
                Append(5),
                Append(4),
                Append2(1),
            ]
        );
    }

    #[test]
    fn instr2_in_place() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        assert_eq!(
            a,
            Value {
                name: 0,
                index: 0,
                ty: Type::Number
            }
        );
        let b = ib.load_const(7.0);
        assert_eq!(
            b,
            Value {
                name: 1,
                index: 1,
                ty: Type::Number
            }
        );
        ib.instr2_in_place(Add, &a, b);
        assert_eq!(ib.stack, [a]);
        assert_eq!(ib.finish(), [LoadConst(5.0), LoadConst(7.0), Add]);
    }

    #[test]
    fn load_store() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        ib.store(Id(0), a);
        assert_eq!(
            ib.defined_vars_and_types(),
            HashMap::from([(Id(0), (Type::Number, VarIndex(0)))])
        );
        let b = ib.load_const(1.0);
        let c = ib.load_const(2.0);
        let d = ib.instr2(Point2, b, c);
        ib.store(Id(1), d);
        assert_eq!(
            ib.defined_vars_and_types(),
            HashMap::from([
                (Id(0), (Type::Number, VarIndex(0))),
                (Id(1), (Type::Point2, VarIndex(3)))
            ])
        );
        assert_eq!(ib.stack, []);
        let a = ib.load(Id(0));
        assert_eq!(
            a,
            Value {
                name: 4,
                index: 0,
                ty: Type::Number
            }
        );
        let d = ib.load(Id(1));
        assert_eq!(
            d,
            Value {
                name: 5,
                index: 1,
                ty: Type::Point2
            }
        );
        let old_a = ib.load_store(Id(0), d);
        assert_eq!(
            ib.defined_vars_and_types(),
            HashMap::from([
                (Id(0), (Type::Point2, VarIndex(0))),
                (Id(1), (Type::Point2, VarIndex(3)))
            ])
        );
        ib.undefine(Id(0));
        assert_eq!(
            ib.defined_vars_and_types(),
            HashMap::from([(Id(1), (Type::Point2, VarIndex(3)))])
        );
        assert_eq!(ib.stack, [a, old_a]);
        let l = ib.build_list(BaseType::Point2, vec![]);
        ib.store(Id(0), l);
        assert_eq!(
            ib.defined_vars_and_types(),
            HashMap::from([
                (Id(0), (Type::Point2List, VarIndex(0))),
                (Id(1), (Type::Point2, VarIndex(3)))
            ])
        );
        assert_eq!(
            ib.finish(),
            [
                LoadConst(5.0),
                Store(VarIndex(0)),
                LoadConst(1.0),
                LoadConst(2.0),
                Store2(VarIndex(3)),
                Load(VarIndex(0)),
                Load2(VarIndex(3)),
                Load1Store2(VarIndex(0)),
                BuildList(0),
                Store(VarIndex(0)),
            ]
        );
    }

    #[test]
    fn error_load_store() {
        let mut ib = InstructionBuilder::default();
        assert_panics(move || ib.load(Id(0)));

        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(5.0);
        ib.store(Id(0), a);
        ib.undefine(Id(0));
        assert_panics(move || ib.load(Id(0)));
    }

    #[test]
    fn if_else() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let b_less_than_c = ib.instr2(LessThan, b, c);
        let jif = ib.jump_if_false(b_less_than_c);
        let d = ib.load_const(5.0);
        let e = ib.load_const(6.0);
        let j = ib.jump(vec![d, e]);
        ib.set_jump_label(jif, &ib.label());
        let d = ib.load_const(7.0);
        let e = ib.load_const(8.0);
        ib.set_jump_label(j, &ib.label());
        assert_eq!(ib.stack, [a, d, e]);
        assert_eq!(
            ib.finish(),
            [
                LoadConst(1.0),
                LoadConst(2.0),
                LoadConst(3.0),
                LessThan,
                JumpIfFalse(8),
                LoadConst(5.0),
                LoadConst(6.0),
                Jump(10),
                LoadConst(7.0),
                LoadConst(8.0)
            ]
        );
    }

    #[test]
    fn error_if_else() {
        let mut ib = InstructionBuilder::default();
        let _a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let b_less_than_c = ib.instr2(LessThan, b, c);
        let jif = ib.jump_if_false(b_less_than_c);
        let d = ib.load_const(5.0);
        let e = ib.load_const(6.0);
        let f = ib.instr2(Point2, d, e);
        let j = ib.jump(vec![f]);
        ib.set_jump_label(jif, &ib.label());
        let _d = ib.load_const(7.0);
        let _e = ib.load_const(8.0);
        assert_panics(move || ib.set_jump_label(j, &ib.label()));

        let mut ib = InstructionBuilder::default();
        let _a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let b_less_than_c = ib.instr2(LessThan, b, c);
        let jif = ib.jump_if_false(b_less_than_c);
        let _d = ib.load_const(5.0);
        let _e = ib.load_const(6.0);
        let _j = ib.jump(vec![]);
        assert_panics(move || ib.set_jump_label(jif, &ib.label()));

        let mut ib = InstructionBuilder::default();
        let _a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let b_less_than_c = ib.instr2(LessThan, b, c);
        let jif = ib.jump_if_false(b_less_than_c);
        let d = ib.load_const(5.0);
        let j = ib.jump(vec![d]);
        ib.set_jump_label(jif, &ib.label());
        let _d = ib.load_const(7.0);
        let _e = ib.load_const(8.0);
        assert_panics(move || ib.set_jump_label(j, &ib.label()));

        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let a_less_than_b = ib.instr2(LessThan, a, b);
        let jif = ib.jump_if_false(a_less_than_b);
        let c = ib.load_const(2.0);
        let _j = ib.jump(vec![c]);
        ib.set_jump_label(jif, &ib.label());
        let _c = ib.load_const(2.0);
        assert_panics(move || ib.finish());
    }

    #[test]
    fn copy() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let d = ib.instr2(Point2, b, c);
        let a_copy = ib.copy(&a);
        let d_copy = ib.copy(&d);
        let d_copy2 = ib.copy(&d);
        assert_eq!(ib.stack, [a, d, a_copy, d_copy, d_copy2]);
        assert_eq!(
            ib.finish(),
            [
                LoadConst(1.0),
                LoadConst(2.0),
                LoadConst(3.0),
                Copy(3),
                Copy(3),
                Copy(3),
                Copy(5),
                Copy(5)
            ]
        );
    }

    #[test]
    fn pop() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let d = ib.instr2(Point2, b, c);
        ib.pop(d);
        ib.pop(a);
        assert_eq!(ib.stack, []);
        assert_eq!(
            ib.finish(),
            [
                LoadConst(1.0),
                LoadConst(2.0),
                LoadConst(3.0),
                Pop(2),
                Pop(1)
            ]
        );
    }

    #[test]
    fn error_pop() {
        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(2.0);
        let c = ib.load_const(3.0);
        let _d = ib.instr2(Point2, b, c);
        assert_panics(move || ib.pop(a));
    }

    #[test]
    fn loop_() {
        let mut ib = InstructionBuilder::default();
        let list = ib.build_list(BaseType::Number, vec![]);
        let n = ib.load_const(5.0);
        let i = ib.load_const(0.0);
        let start = ib.label();
        let i_copy = ib.copy(&i);
        let n_copy = ib.copy(&n);
        let i_lt_n = ib.instr2(LessThan, i_copy, n_copy);
        let jif = ib.jump_if_false(i_lt_n);
        let i_copy = ib.copy(&i);
        let two = ib.load_const(2.0);
        let i_squared = ib.instr2(Pow, i_copy, two);
        ib.append(&list, i_squared);
        let jump = ib.jump(vec![]);
        ib.set_jump_label(jump, &start);
        ib.set_jump_label(jif, &ib.label());
        ib.pop(i);
        ib.pop(n);
        assert_eq!(ib.stack, [list]);
        assert_eq!(
            ib.finish(),
            [
                BuildList(0),
                LoadConst(5.0),
                LoadConst(0.0),
                Copy(1),
                Copy(3),
                LessThan,
                JumpIfFalse(12),
                Copy(1),
                LoadConst(2.0),
                Pow,
                Append(3),
                Jump(3),
                Pop(1),
                Pop(1),
            ]
        );
    }

    #[test]
    fn error_loop() {
        let mut ib = InstructionBuilder::default();
        let list = ib.build_list(BaseType::Number, vec![]);
        let n = ib.load_const(5.0);
        let i = ib.load_const(0.0);
        let start = ib.label();
        let i_copy = ib.copy(&i);
        let n_copy = ib.copy(&n);
        let i_lt_n = ib.instr2(LessThan, i_copy, n_copy);
        let _jif = ib.jump_if_false(i_lt_n);
        let _oops = ib.load_const(9.0);
        let i_copy = ib.copy(&i);
        let two = ib.load_const(2.0);
        let i_squared = ib.instr2(Pow, i_copy, two);
        ib.append(&list, i_squared);
        let jump = ib.jump(vec![]);
        assert_panics(move || ib.set_jump_label(jump, &start));
    }

    #[test]
    fn swap() {
        let mut ib = InstructionBuilder::default();
        let mut a = ib.build_list(BaseType::Point2, vec![]);
        let b = ib.load_const(1.0);
        let c = ib.load_const(2.0);
        let d = ib.instr2(Point2, b, c);
        let mut e = ib.load_const(3.0);
        ib.swap(&mut e, &mut a);
        assert_eq!(
            e,
            Value {
                name: 4,
                index: 0,
                ty: Type::Number
            }
        );
        assert_eq!(
            a,
            Value {
                name: 0,
                index: 2,
                ty: Type::Point2List
            }
        );
        assert_eq!(ib.stack, [e, d, a]);
        assert_eq!(
            ib.finish(),
            [
                BuildList(0),
                LoadConst(1.0),
                LoadConst(2.0),
                LoadConst(3.0),
                Swap(4)
            ]
        );
    }

    #[test]
    fn error_swap() {
        let mut ib = InstructionBuilder::default();
        let mut a = ib.build_list(BaseType::Point2, vec![]);
        let b = ib.load_const(1.0);
        let c = ib.load_const(2.0);
        let mut d = ib.instr2(Point2, b, c);
        let _e = ib.load_const(3.0);
        assert_panics(move || ib.swap(&mut d, &mut a));

        let mut ib = InstructionBuilder::default();
        let a = ib.load_const(1.0);
        let b = ib.load_const(1.0);
        let mut c = ib.instr2(Point2, a, b);
        let d = ib.load_const(1.0);
        let e = ib.load_const(1.0);
        let mut f = ib.instr2(Point2, d, e);
        assert_panics(move || ib.swap(&mut c, &mut f));
    }

    #[test]
    fn swap_pop() {
        let mut ib = InstructionBuilder::default();
        let a = ib.build_list(BaseType::Point2, vec![]);
        let b = ib.load_const(1.0);
        let c = ib.load_const(2.0);
        let d = ib.instr2(Point2, b, c);
        let e = ib.load_const(3.0);
        let f = ib.load_const(4.0);
        let g = ib.load_const(5.0);
        let h = ib.instr2(Point2, f, g);
        let mut i = ib.build_list(BaseType::Number, vec![]);
        ib.swap_pop(&mut i, vec![d, e, h]);
        assert_eq!(
            i,
            Value {
                name: 8,
                index: 1,
                ty: Type::NumberList
            }
        );
        assert_eq!(ib.stack, [a, i]);
        assert_eq!(
            ib.finish(),
            [
                BuildList(0),
                LoadConst(1.0),
                LoadConst(2.0),
                LoadConst(3.0),
                LoadConst(4.0),
                LoadConst(5.0),
                BuildList(0),
                Swap(6),
                Pop(5)
            ]
        )
    }

    #[test]
    fn error_swap_pop() {
        let mut ib = InstructionBuilder::default();
        let _a = ib.build_list(BaseType::Point2, vec![]);
        let b = ib.load_const(1.0);
        let c = ib.load_const(2.0);
        let d = ib.instr2(Point2, b, c);
        let _e = ib.load_const(3.0);
        let f = ib.load_const(4.0);
        let g = ib.load_const(5.0);
        let h = ib.instr2(Point2, f, g);
        let mut i = ib.build_list(BaseType::Number, vec![]);
        assert_panics(move || ib.swap_pop(&mut i, vec![d, h]));

        let mut ib = InstructionBuilder::default();
        let _a = ib.build_list(BaseType::Point2, vec![]);
        let b = ib.load_const(1.0);
        let c = ib.load_const(2.0);
        let _d = ib.instr2(Point2, b, c);
        let e = ib.load_const(3.0);
        let mut f = ib.load_const(4.0);
        let _g = ib.load_const(5.0);
        assert_panics(move || ib.swap_pop(&mut f, vec![e]));
    }
}
