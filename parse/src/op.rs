use std::{
    fmt::Display,
    iter::{repeat, zip},
};

use crate::type_checker::Type;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Signature {
    pub param_types: &'static [Type],
    pub return_type: Type,
}

macro_rules! declare_ops {
    (
        $( #[$meta:meta] )*
        // include the literal name of the enum to make searching for the definition easier
        $vis:vis enum Op => {
            $(
                $op:ident( $( $arg_ty:ident ),* ) -> $ret_ty:ident
            ),+ $(,)?
        }
    ) => {
        $( #[$meta] )*
        $vis enum Op {
            $(
                #[doc = concat!( "(", stringify!( $( [ $arg_ty ] ),*), ") => [", stringify!( $ret_ty ), "]") ]
                $op
            ),+
        }
        impl Op {
            $vis const fn sig(self) -> Signature {
                match self {
                    $(
                        Op::$op => {
                            Signature {
                                param_types: &[
                                    $(
                                        $arg_ty
                                    ),*
                                ],
                                return_type: $ret_ty
                            }
                        }
                    ),+
                }
            }
        }
    };
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpName {
    //
    Neg,
    Fac,
    Sqrt,
    Norm,
    PointX,
    PointY,
    PointZ,
    ColorR,
    ColorG,
    ColorB,
    //
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Dot,
    Cross,
    Point,
    Index,
    And,
    Or,
    //
    Ln,
    Exp,
    Erf,
    Sin,
    Cos,
    Tan,
    Sec,
    Csc,
    Cot,
    Sinh,
    Cosh,
    Tanh,
    Sech,
    Csch,
    Coth,
    Asin,
    Acos,
    Atan,
    Asec,
    Acsc,
    Acot,
    Asinh,
    Acosh,
    Atanh,
    Asech,
    Acsch,
    Acoth,
    Arg,
    Abs,
    Sgn,
    Round,
    Floor,
    Ceil,
    Mod,
    Midpoint,
    Distance,
    All,
    Any,
    Min,
    Max,
    Median,
    Argmin,
    Argmax,
    Total,
    Mean,
    Count,
    Repeat,
    Unique,
    UniquePerm,
    Sort,
    SortPerm,
    Polygon,
    Vertices,
    Rgb,
    Hsv,
    Random { expression_seed: u64, position: u64 },
    Shuffle { expression_seed: u64, position: u64 },
    Join,
}
use Type::{
    Bool as B, BoolList as BL, Color as C, ColorList as CL, Number as N, NumberList as NL,
    Point2 as P2, Point2List as P2L, Point3 as P3, Point3List as P3L, Polygon as Pg,
    PolygonList as PgL, RandomSeed as S,
};
declare_ops! {
    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    pub enum Op => {
        // special unary
        NegNumber(N) -> N,
        NegPoint2(P2) -> P2,
        NegPoint3(P3) -> P3,
        Fac(N) -> N,
        Sqrt(N) -> N,
        Mag2(P2) -> N,
        Mag3(P3) -> N,
        Point2X(P2) -> N,
        Point2Y(P2) -> N,
        Point3X(P3) -> N,
        Point3Y(P3) -> N,
        Point3Z(P3) -> N,
        ColorR(C) -> N,
        ColorG(C) -> N,
        ColorB(C) -> N,

        // binary
        AddNumber(N, N) -> N,
        AddPoint2(P2, P2) -> P2,
        AddPoint3(P3, P3) -> P3,
        SubNumber(N, N) -> N,
        SubPoint2(P2, P2) -> P2,
        SubPoint3(P3, P3) -> P3,
        MulNumber(N, N) -> N,
        MulNumberPoint2(N, P2) -> P2,
        MulNumberPoint3(N, P3) -> P3,
        DivNumber(N, N) -> N,
        DivPoint2Number(P2, N) -> P2,
        DivPoint3Number(P3, N) -> P3,
        Pow(N, N) -> N,
        Dot2(P2, P2) -> N,
        Dot3(P3, P3) -> N,
        Cross(P3, P3) -> P3,
        Point2(N, N) -> P2,
        Point3(N, N, N) -> P3,
        IndexNumberList(NL, N) -> N,
        IndexPoint2List(P2L, N) -> P2,
        IndexPoint3List(P3L, N) -> P3,
        IndexPolygonList(PgL, N) -> Pg,
        IndexColorList(CL, N) -> C,
        IndexBoolList(BL, N) -> B,
        FilterNumberList(NL, BL) -> NL,
        FilterPoint2List(P2L, BL) -> P2L,
        FilterPoint3List(P3L, BL) -> P3L,
        FilterPolygonList(PgL, BL) -> PgL,
        FilterColorList(CL, BL) -> CL,
        FilterBoolList(BL, BL) -> BL,
        And(B, B) -> B,
        Or(B, B) -> B,

        // builtins
        Ln(N) -> N,
        Exp(N) -> N,
        Erf(N) -> N,
        Sin(N) -> N,
        Cos(N) -> N,
        Tan(N) -> N,
        Sec(N) -> N,
        Csc(N) -> N,
        Cot(N) -> N,
        Sinh(N) -> N,
        Cosh(N) -> N,
        Tanh(N) -> N,
        Sech(N) -> N,
        Csch(N) -> N,
        Coth(N) -> N,
        Asin(N) -> N,
        Acos(N) -> N,
        Atan(N) -> N,
        Atan2(N, N) -> N,
        Asec(N) -> N,
        Acsc(N) -> N,
        Acot(N) -> N,
        Asinh(N) -> N,
        Acosh(N) -> N,
        Atanh(N) -> N,
        Asech(N) -> N,
        Acsch(N) -> N,
        Acoth(N) -> N,
        Abs(N) -> N,
        Sgn(N) -> N,
        ArgPoint(P2) -> N,
        Round(N) -> N,
        RoundWithPrecision(N, N) -> N,
        Floor(N) -> N,
        Ceil(N) -> N,
        Mod(N, N) -> N,
        Midpoint2(P2, P2) -> P2,
        Midpoint3(P3, P3) -> P3,
        Distance2(P2, P2) -> N,
        Distance3(P3, P3) -> N,
        All(BL) -> B,
        Any(BL) -> B,
        Min(NL) -> N,
        Max(NL) -> N,
        Median(NL) -> N,
        Argmin(NL) -> N,
        Argmax(NL) -> N,
        TotalNumber(NL) -> N,
        TotalPoint2(P2L) -> P2,
        TotalPoint3(P3L) -> P3,
        MeanNumber(NL) -> N,
        MeanPoint2(P2L) -> P2,
        MeanPoint3(P3L) -> P3,
        CountNumber(NL) -> N,
        CountPoint2(P2L) -> N,
        CountPoint3(P3L) -> N,
        CountPolygon(PgL) -> N,
        CountColor(CL) -> N,
        CountBool(BL) -> N,
        RepeatNumber(N, N) -> NL,
        RepeatPoint2(P2, N) -> P2L,
        RepeatPoint3(P3, N) -> P3L,
        RepeatPolygon(Pg, N) -> PgL,
        RepeatColor(C, N) -> CL,
        RepeatBool(B, N) -> BL,
        RepeatNumberList(NL, NL) -> NL,
        RepeatPoint2List(P2L, NL) -> P2L,
        RepeatPoint3List(P3L, NL) -> P3L,
        RepeatPolygonList(PgL, NL) -> PgL,
        RepeatColorList(CL, NL) -> CL,
        RepeatBoolList(BL, NL) -> BL,
        UniqueNumber(NL) -> NL,
        UniquePoint2(P2L) -> P2L,
        UniquePoint3(P3L) -> P3L,
        UniquePolygon(PgL) -> PgL,
        UniqueColor(CL) -> CL,
        UniqueBool(BL) -> BL,
        UniquePermNumber(NL) -> NL,
        UniquePermPoint2(P2L) -> NL,
        UniquePermPoint3(P3L) -> NL,
        UniquePermPolygon(PgL) -> NL,
        UniquePermColor(CL) -> NL,
        UniquePermBool(BL) -> NL,
        Sort(NL) -> NL,
        SortKeyNumber(NL, NL) -> NL,
        SortKeyPoint2(P2L, NL) -> P2L,
        SortKeyPoint3(P3L, NL) -> P3L,
        SortKeyPolygon(PgL, NL) -> PgL,
        SortKeyColor(CL, NL) -> CL,
        SortKeyBool(BL, NL) -> BL,
        SortPerm(NL) -> NL,
        Polygon(P2L) -> Pg,
        Vertices(Pg) -> P2L,
        Rgb(N, N, N) -> C,
        RgbPoint(P3) -> C,
        Hsv(N, N, N) -> C,
        HsvPoint(P3) -> C,
        // These are handled as special cases, the type signatures are just for documentation
        Random(S) -> N,
        ShufflePerm(S, N) -> NL,
        CombineSeeds(S, S) -> S,
        Hash(/* any */) -> S,
        // These have more complicated type signatures than what we can represent (due to potential list of list)
        // and are thus left taking "no" input and handled as a special case
        JoinNumber() -> NL,
        JoinPoint2() -> P2L,
        JoinPoint3() -> P3L,
        JoinPolygon() -> PgL,
        JoinColor() -> CL,
        JoinBool() -> BL,
    }
}
impl OpName {
    pub(crate) const fn overloads(&self) -> &'static [Op] {
        use Op::*;
        match self {
            OpName::Neg => &[NegNumber, NegPoint2, NegPoint3],
            OpName::Fac => &[Fac],
            OpName::Sqrt => &[Sqrt],
            OpName::Norm => &[Abs, Mag2, Mag3],
            OpName::PointX => &[Point2X, Point3X],
            OpName::PointY => &[Point2Y, Point3Y],
            OpName::PointZ => &[Point3Z],
            OpName::ColorR => &[ColorR],
            OpName::ColorG => &[ColorG],
            OpName::ColorB => &[ColorB],
            OpName::Add => &[AddNumber, AddPoint2, AddPoint3],
            OpName::Sub => &[SubNumber, SubPoint2, SubPoint3],
            OpName::Mul => &[MulNumber, MulNumberPoint2, MulNumberPoint3],
            OpName::Div => &[DivNumber, DivPoint2Number, DivPoint3Number],
            OpName::Pow => &[Pow],
            OpName::Dot => &[MulNumber, MulNumberPoint2, MulNumberPoint3, Dot2, Dot3],
            OpName::Cross => &[MulNumber, MulNumberPoint2, MulNumberPoint3, Cross],
            OpName::Point => &[Point2, Point3],
            OpName::Index => &[
                IndexNumberList,
                IndexPoint2List,
                IndexPoint3List,
                IndexPolygonList,
                IndexColorList,
                IndexBoolList,
                FilterNumberList,
                FilterPoint2List,
                FilterPoint3List,
                FilterPolygonList,
                FilterColorList,
                FilterBoolList,
            ],
            OpName::And => &[And],
            OpName::Or => &[Or],
            OpName::Ln => &[Ln],
            OpName::Exp => &[Exp],
            OpName::Erf => &[Erf],
            OpName::Sin => &[Sin],
            OpName::Cos => &[Cos],
            OpName::Tan => &[Tan],
            OpName::Sec => &[Sec],
            OpName::Csc => &[Csc],
            OpName::Cot => &[Cot],
            OpName::Sinh => &[Sinh],
            OpName::Cosh => &[Cosh],
            OpName::Tanh => &[Tanh],
            OpName::Sech => &[Sech],
            OpName::Csch => &[Csch],
            OpName::Coth => &[Coth],
            OpName::Asin => &[Asin],
            OpName::Acos => &[Acos],
            OpName::Atan => &[Atan, Atan2],
            OpName::Asec => &[Asec],
            OpName::Acsc => &[Acsc],
            OpName::Acot => &[Acot],
            OpName::Asinh => &[Asinh],
            OpName::Acosh => &[Acosh],
            OpName::Atanh => &[Atanh],
            OpName::Asech => &[Asech],
            OpName::Acsch => &[Acsch],
            OpName::Acoth => &[Acoth],
            OpName::Abs => &[Abs],
            OpName::Sgn => &[Sgn],
            OpName::Arg => &[ArgPoint],
            OpName::Round => &[Round, RoundWithPrecision],
            OpName::Floor => &[Floor],
            OpName::Ceil => &[Ceil],
            OpName::Mod => &[Mod],
            OpName::Midpoint => &[Midpoint2, Midpoint3],
            OpName::Distance => &[Distance2, Distance3],
            OpName::All => &[All],
            OpName::Any => &[Any],
            OpName::Min => &[Min],
            OpName::Max => &[Max],
            OpName::Median => &[Median],
            OpName::Argmin => &[Argmin],
            OpName::Argmax => &[Argmax],
            OpName::Total => &[TotalNumber, TotalPoint2, TotalPoint3],
            OpName::Mean => &[MeanNumber, MeanPoint2, MeanPoint3],
            OpName::Count => &[
                CountNumber,
                CountPoint2,
                CountPoint3,
                CountPolygon,
                CountColor,
                CountBool,
            ],
            OpName::Repeat => &[
                RepeatNumber,
                RepeatPoint2,
                RepeatPoint3,
                RepeatPolygon,
                RepeatColor,
                RepeatBool,
                RepeatNumberList,
                RepeatPoint2List,
                RepeatPoint3List,
                RepeatPolygonList,
                RepeatColorList,
                RepeatBoolList,
            ],
            OpName::Unique => &[
                UniqueNumber,
                UniquePoint2,
                UniquePoint3,
                UniquePolygon,
                UniqueColor,
                UniqueBool,
            ],
            OpName::UniquePerm => &[
                UniquePermNumber,
                UniquePermPoint2,
                UniquePermPoint3,
                UniquePermPolygon,
                UniquePermColor,
                UniquePermBool,
            ],
            OpName::Sort => &[
                Sort,
                SortKeyNumber,
                SortKeyPoint2,
                SortKeyPoint3,
                SortKeyPolygon,
                SortKeyColor,
                SortKeyBool,
            ],
            OpName::SortPerm => &[SortPerm],
            OpName::Polygon => &[Polygon],
            OpName::Vertices => &[Vertices],
            OpName::Rgb => &[Rgb, RgbPoint],
            OpName::Hsv => &[Hsv, HsvPoint],
            OpName::Random { .. } => &[],
            OpName::Shuffle { .. } => &[],
            OpName::Join => &[],
        }
    }
}
impl SatisfyMeta<()> {
    fn try_satisfy_param(supplied: Type, desired: Type) -> Option<Self> {
        // EmptyList "coerces" to any parameter type
        if supplied == Type::EmptyList {
            return Some(Self::Empty);
        }
        match (supplied, desired) {
            (s, d) if s == d => Some(Self::ExactMatch),
            (s, d) if Type::single(s.base()) == d => Some(Self::NeedsBroadcast(())),
            _ => None,
        }
    }
    fn combine(self, other: Self) -> Self {
        match other {
            SatisfyMeta::Empty => SatisfyMeta::Empty,
            SatisfyMeta::NeedsBroadcast(_) => match self {
                SatisfyMeta::ExactMatch | SatisfyMeta::NeedsBroadcast(()) => other,
                SatisfyMeta::Empty => self,
            },
            SatisfyMeta::ExactMatch => self,
        }
    }
    fn needs_broadcast(self) -> bool {
        matches!(self, Self::NeedsBroadcast(()))
    }
}
impl Signature {
    fn satisfies(
        self,
        candidate_types: impl Iterator<Item = Type> + Clone,
    ) -> Option<SigSatisfies<impl Iterator<Item = CoercionMeta> + Clone>> {
        fn try_satisfy_inner(
            candidates: impl Iterator<Item = Type> + Clone,
            desired: impl Iterator<Item = Type> + Clone,
        ) -> Option<(usize, SatisfyMeta<()>)> {
            // assume we have an exact match
            let mut s = SatisfyMeta::ExactMatch;
            let it = zip(candidates, desired.map(Some).chain(repeat(None)));

            let mut len = 0usize;
            for (supplied, desired) in it {
                len += 1;
                let desired = desired?;
                s = s.combine(SatisfyMeta::try_satisfy_param(supplied, desired)?);
            }
            Some((len, s))
        }
        // functions that map (List) -> Scalar get special calling semantics when called with patterns of arguments
        // eg min(1,2,3) should produce Op::Min { args: [ List [N1, N2, N3] ] } instead of Op::Min { args: [ N1, N2, N3 ] }
        // further, this effect can be broadcast e.g min(1, [2,3]) produces
        // Broadcast { scalars: Assign A1 N1, vectors: Assign A2 [N2, N3], body: Op::Min {args: [ List [ A1, A2 ] ] } }
        // instead of Op::Min { args: [ N1, List [ N2, N3 ] ] }
        let is_splat_candidate = self.param_types.len() == 1
            && self.param_types.first().unwrap().is_list()
            && !self.return_type.is_list();
        let mut needs_splat = false;

        let (len, meta) =
            try_satisfy_inner(candidate_types.clone(), self.param_types.iter().copied()).or_else(
                || {
                    is_splat_candidate
                        .then(|| {
                            let r = try_satisfy_inner(
                                candidate_types.clone(),
                                repeat(self.param_types[0].as_single()),
                            );
                            if r.is_some() {
                                needs_splat = true;
                            }
                            r
                        })
                        .flatten()
                },
            )?;
        if len < self.param_types.len() {
            return None;
        }
        let return_ty = match meta {
            SatisfyMeta::ExactMatch | SatisfyMeta::Empty => self.return_type,
            SatisfyMeta::NeedsBroadcast(_) => {
                if self.return_type.is_list() {
                    return None;
                } else {
                    self.return_type.as_list()
                }
            }
        };
        let meta = meta.map_iter(|_| {
            zip(
                candidate_types,
                self.param_types
                    .iter()
                    .copied()
                    .map(Some)
                    .chain(repeat(None)),
            )
            .map(move |(param_ty, desired_ty)| {
                SatisfyMeta::try_satisfy_param(
                    param_ty,
                    needs_splat
                        .then_some(self.param_types[0].as_single())
                        .or(desired_ty)
                        .expect("desired type should be present"),
                )
                .expect("tried to check coercion for parameter but failed after precheck")
                .needs_broadcast()
            })
        });
        Some(SigSatisfies {
            return_ty,
            splat: needs_splat,
            meta,
        })
    }
}
#[derive(Debug, PartialEq)]
pub(crate) struct SigSatisfies<T> {
    pub(crate) return_ty: Type,
    pub(crate) splat: bool,
    pub(crate) meta: SatisfyMeta<T>,
}
#[derive(Debug, PartialEq)]
pub(crate) enum SatisfyMeta<T> {
    Empty,
    NeedsBroadcast(T),
    ExactMatch,
}
impl<T> SatisfyMeta<T> {
    fn map_iter<U>(self, f: impl FnOnce(T) -> U) -> SatisfyMeta<U> {
        match self {
            SatisfyMeta::Empty => SatisfyMeta::Empty,
            SatisfyMeta::NeedsBroadcast(it) => SatisfyMeta::NeedsBroadcast(f(it)),
            SatisfyMeta::ExactMatch => SatisfyMeta::ExactMatch,
        }
    }
}
pub(crate) type CoercionMeta = bool;

impl<T: Iterator<Item = CoercionMeta> + Clone> SigSatisfies<T> {
    fn unify(this: (Op, Self), other: (Option<Op>, Self)) -> Result<(Option<Op>, Self), OpError> {
        let this_op = Some(this.0);
        let other_op = other.0;
        let (this, other) = (this.1, other.1);
        match (this.meta, other.meta) {
            (SatisfyMeta::Empty, SatisfyMeta::Empty) => {
                // preserve return type iff all matched overloads agree exactly
                Ok(if this.return_ty == other.return_ty {
                    (
                        None,
                        SigSatisfies {
                            return_ty: this.return_ty,
                            meta: SatisfyMeta::Empty,
                            splat: false,
                        },
                    )
                } else {
                    (
                        None,
                        SigSatisfies {
                            return_ty: Type::EmptyList,
                            meta: SatisfyMeta::Empty,
                            splat: false,
                        },
                    )
                })
            }
            _ => Err(OpError::Internal(format!(
                "failed to unify ambiguous overloads {this_op:#?} and {other_op:#?}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum OpError {
    Internal(String),
    NoOverload(OpName, Vec<Type>),
}

impl OpName {
    fn to_str(self) -> &'static str {
        match self {
            OpName::Neg => "negate",
            OpName::Fac => "factorial",
            OpName::Sqrt => "sqrt",
            OpName::Norm => "abs",
            OpName::PointX => ".x",
            OpName::PointY => ".y",
            OpName::PointZ => ".z",
            OpName::ColorR => ".r",
            OpName::ColorG => ".g",
            OpName::ColorB => ".b",
            OpName::Add => "add",
            OpName::Sub => "subtract",
            OpName::Mul => "multiply",
            OpName::Div => "divide",
            OpName::Pow => "pow",
            OpName::Dot => "multiply",
            OpName::Cross => "multiply",
            OpName::Point => "point",
            OpName::Index => "index",
            OpName::And => "and",
            OpName::Or => "or",
            OpName::Ln => "ln",
            OpName::Exp => "exp",
            OpName::Erf => "erf",
            OpName::Sin => "sin",
            OpName::Cos => "cos",
            OpName::Tan => "tan",
            OpName::Sec => "sec",
            OpName::Csc => "csc",
            OpName::Cot => "cot",
            OpName::Sinh => "sinh",
            OpName::Cosh => "cosh",
            OpName::Tanh => "tanh",
            OpName::Sech => "sech",
            OpName::Csch => "csch",
            OpName::Coth => "coth",
            OpName::Asin => "arcsin",
            OpName::Acos => "arccos",
            OpName::Atan => "arctan",
            OpName::Asec => "arcsec",
            OpName::Acsc => "arccsc",
            OpName::Acot => "arccot",
            OpName::Asinh => "arcsinh",
            OpName::Acosh => "arccosh",
            OpName::Atanh => "arctanh",
            OpName::Asech => "arcsech",
            OpName::Acsch => "arccsch",
            OpName::Acoth => "arccoth",
            OpName::Abs => "abs",
            OpName::Sgn => "sign",
            OpName::Arg => "arg",
            OpName::Round => "round",
            OpName::Floor => "floor",
            OpName::Ceil => "ceil",
            OpName::Mod => "mod",
            OpName::Midpoint => "midpoint",
            OpName::Distance => "distance",
            OpName::All => "all",
            OpName::Any => "any",
            OpName::Min => "min",
            OpName::Max => "max",
            OpName::Median => "median",
            OpName::Argmin => "argmin",
            OpName::Argmax => "argmax",
            OpName::Total => "total",
            OpName::Mean => "mean",
            OpName::Count => "count",
            OpName::Repeat => "repeat",
            OpName::Unique => "unique",
            OpName::UniquePerm => "uniquePerm",
            OpName::Sort => "sort",
            OpName::SortPerm => "sortPerm",
            OpName::Polygon => "polygon",
            OpName::Vertices => "vertices",
            OpName::Rgb => "rgb",
            OpName::Hsv => "hsv",
            OpName::Random { .. } => "random",
            OpName::Shuffle { .. } => "shuffle",
            OpName::Join => "join",
        }
    }
}

impl Display for OpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpError::Internal(e) => write!(f, "[internal] {e}"),
            OpError::NoOverload(op, a) => match op {
                OpName::Neg => write!(f, "cannot negate {}", a[0]),
                OpName::Sqrt => write!(f, "cannot take the square root of {}", a[0]),
                OpName::Norm => write!(f, "cannot take the absolute value of {}", a[0]),
                OpName::PointX
                | OpName::PointY
                | OpName::PointZ
                | OpName::ColorR
                | OpName::ColorG
                | OpName::ColorB => {
                    write!(f, "cannot access coordinate '{}' of {}", op.to_str(), a[0])
                }
                OpName::Add => write!(f, "cannot add {} and {}", a[0], a[1]),
                OpName::Sub => write!(f, "cannot subtract {1} from {0}", a[0], a[1]),
                OpName::Cross
                    if a[0].as_single() == Type::Point2 && a[1].as_single() == Type::Point2 =>
                {
                    write!(f, "cannot take the cross product of {} and {}", a[0], a[1])
                }
                OpName::Mul | OpName::Dot | OpName::Cross => {
                    write!(f, "cannot multiply {} by {}", a[0], a[1])
                }
                OpName::Div => write!(f, "cannot divide {} by {}", a[0], a[1]),
                OpName::Pow => write!(f, "cannot raise {} to {}", a[0], a[1]),
                OpName::Point => {
                    if let Some(t) = a.iter().find(|&&t| {
                        t != Type::Number && t != Type::NumberList && t != Type::EmptyList
                    }) {
                        write!(f, "cannot use {t} as a coordinate of a point",)
                    } else {
                        write!(f, "[internal] failed to create point from {a:?}")
                    }
                }
                OpName::Index => write!(f, "cannot index {} with {}", a[0], a[1]),
                _ => write!(
                    f,
                    "function '{}' cannot be applied to {}",
                    op.to_str(),
                    match &a[..] {
                        [] => "nothing".into(),
                        [a] => a.to_string(),
                        [first @ .., last] => format!(
                            "{} and {last}",
                            first
                                .iter()
                                .map(|t| t.to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    }
                ),
            },
        }
    }
}

impl OpName {
    pub(crate) fn overload_for(
        self,
        ptypes: impl DoubleEndedIterator<Item = Type> + Clone,
    ) -> Result<
        (
            Option<Op>,
            SigSatisfies<impl Iterator<Item = CoercionMeta> + Clone>,
        ),
        OpError,
    > {
        self.overloads()
            .iter()
            .copied()
            .try_fold(None, |prev, op| {
                let this = op.sig().satisfies(ptypes.clone()).map(|v| (op, v));
                Ok(match (this, prev) {
                    (None, None) => None,
                    (None, Some(a)) => Some(a),
                    (Some((op, s)), None) => Some((Some(op), s)),
                    (Some(this), Some(prev)) => Some(SigSatisfies::unify(this, prev)?),
                })
            })
            .and_then(|v| v.ok_or_else(|| OpError::NoOverload(self, ptypes.collect())))
    }
}

#[cfg(test)]
mod tests {

    use crate::{
        op::{CoercionMeta, Op, OpError, OpName, SigSatisfies},
        type_checker::Type,
    };

    type MatchedOverload = (Option<Op>, SigSatisfies<Vec<CoercionMeta>>);
    impl<T> SigSatisfies<T> {
        fn map_iter<U>(self, f: impl FnOnce(T) -> U) -> SigSatisfies<U> {
            let Self {
                return_ty,
                splat,
                meta,
            } = self;
            SigSatisfies {
                return_ty,
                splat,
                meta: meta.map_iter(f),
            }
        }
    }
    fn try_get_overload(op: OpName, req: &[Type]) -> Result<MatchedOverload, OpError> {
        op.overload_for(req.iter().copied())
            .map(|v| (v.0, v.1.map_iter(|a| a.collect())))
    }
    #[track_caller]
    fn get(op: OpName, req: &[Type]) -> MatchedOverload {
        try_get_overload(op, req).expect("expected a match")
    }
    #[track_caller]
    fn empty_list_of(v: &MatchedOverload, of: Type) {
        assert!(
            matches!(
                &v.1,
                &SigSatisfies {
                    return_ty: _,
                    meta: crate::op::SatisfyMeta::Empty,
                    splat: _
                }
            ) && v.1.return_ty == of
        )
    }
    #[track_caller]
    fn exact_match(v: &MatchedOverload, resolved: Op, splat: bool) {
        assert_eq!(
            v,
            &(
                Some(resolved),
                SigSatisfies {
                    return_ty: resolved.sig().return_type,
                    meta: crate::op::SatisfyMeta::ExactMatch,
                    splat
                }
            )
        );
    }
    #[track_caller]
    fn has_op(v: &MatchedOverload, op: Op) {
        assert_eq!(v.0, Some(op))
    }
    #[track_caller]
    fn splat(v: &MatchedOverload) {
        assert!(v.1.splat)
    }
    #[track_caller]
    fn has_coercions(v: &MatchedOverload, broadcast: &[CoercionMeta]) {
        match &v.1.meta {
            super::SatisfyMeta::NeedsBroadcast(c) => assert_eq!(c, broadcast),
            super::SatisfyMeta::Empty | super::SatisfyMeta::ExactMatch => {
                panic!("expected a list of coercions")
            }
        }
    }
    use OpName::*;
    use Type as Ty;
    use Type::{EmptyList, Number, NumberList};
    #[test]
    fn shrimple_ops() {
        exact_match(&get(Add, &[Number, Number]), Op::AddNumber, false);
        exact_match(&get(Mul, &[Number, Ty::Point2]), Op::MulNumberPoint2, false);

        empty_list_of(&get(Add, &[Number, EmptyList]), Number);
        empty_list_of(&get(Add, &[EmptyList, Number]), Number);
        empty_list_of(&get(Add, &[EmptyList, EmptyList]), EmptyList);

        let s = get(Min, &[NumberList, Number]);
        splat(&s);
        has_coercions(&s, &[true, false]);
        has_op(&s, Op::Min);

        let s = get(Min, &[Number, NumberList]);
        splat(&s);
        has_coercions(&s, &[false, true]);
        has_op(&s, Op::Min);

        let s = get(Min, &[EmptyList, EmptyList, EmptyList, EmptyList, Number]);
        empty_list_of(&s, Number);
        let s = get(Min, &[EmptyList, EmptyList, EmptyList, EmptyList]);
        dbg!(&s);
        empty_list_of(&s, Number);
        let s = get(Index, &[EmptyList, Type::BoolList]);
        empty_list_of(&s, EmptyList);

        let s = get(Min, &[NumberList]);
        exact_match(&s, Op::Min, false);
        let s = get(Min, &[Number]);
        splat(&s);
        exact_match(&s, Op::Min, true);
        let s = get(Index, &[EmptyList, EmptyList]);
        empty_list_of(&s, EmptyList);
    }
}
