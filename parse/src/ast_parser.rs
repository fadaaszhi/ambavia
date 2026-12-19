use crate::{
    ast::*,
    latex_tree::Node,
    latex_tree_flattener::{Token, flatten},
    op::OpName,
};

struct Tokens<'a> {
    tokens: &'a [Token<'a>],
    index: usize,
    end_token: Token<'a>,
}

impl<'a> Tokens<'a> {
    fn new(tokens: &'a [Token], end_token: Token<'a>) -> Self {
        Self {
            tokens,
            index: 0,
            end_token,
        }
    }

    fn peek(&self) -> &Token<'a> {
        self.tokens.get(self.index).unwrap_or(&self.end_token)
    }

    fn next(&mut self) -> &Token<'a> {
        self.tokens
            .get(self.index)
            .inspect(|_| {
                self.index += 1;
            })
            .unwrap_or(&self.end_token)
    }

    fn expect(&mut self, token: Token) -> Result<&Token<'a>, String> {
        let next = self.next();

        if next == &token {
            Ok(next)
        } else {
            Err(format!(
                "expected {}, found {}",
                token.to_small_string(),
                next.to_small_string()
            ))
        }
    }
}

fn parse_number(tokens: &mut Tokens) -> Result<Expression, String> {
    match tokens.next() {
        Token::Number(x) => Ok(Expression::Number(x.parse().unwrap_or_else(|s| {
            panic!("flattener should have produced valid number, got '{x}' ({s})")
        }))),
        other => Err(format!(
            "expected number, found {}",
            other.to_small_string()
        )),
    }
}

fn trig_inverse(name: &str) -> Option<&'static str> {
    Some(match name {
        "sin" => "arcsin",
        "cos" => "arccos",
        "tan" => "arctan",
        "sec" => "arcsec",
        "csc" => "arccsc",
        "cot" => "arccot",
        "sinh" => "arcsinh",
        "cosh" => "arccosh",
        "tanh" => "arctanh",
        "sech" => "arcsech",
        "csch" => "arccsch",
        "coth" => "arccoth",
        "arcsin" => "sin",
        "arccos" => "cos",
        "arctan" => "tan",
        "arcsec" => "sec",
        "arccsc" => "csc",
        "arccot" => "cot",
        "arcsinh" | "arsinh" => "sinh",
        "arccosh" | "arcosh" => "cosh",
        "arctanh" | "artanh" => "tanh",
        "arcsech" | "arsech" => "sech",
        "arccsch" | "arcsch" => "csch",
        "arccoth" | "arcoth" => "coth",
        _ => return None,
    })
}

fn allows_no_parentheses(name: &str) -> bool {
    matches!(
        name,
        "sin"
            | "cos"
            | "tan"
            | "sec"
            | "csc"
            | "cot"
            | "sinh"
            | "cosh"
            | "tanh"
            | "sech"
            | "csch"
            | "coth"
            | "arcsin"
            | "arccos"
            | "arctan"
            | "arcsec"
            | "arccsc"
            | "arccot"
            | "arcsinh"
            | "arsinh"
            | "arccosh"
            | "arcosh"
            | "arctanh"
            | "artanh"
            | "arcsech"
            | "arsech"
            | "arccsch"
            | "arcsch"
            | "arccoth"
            | "arcoth"
            | "ln"
    )
}

fn parse_ident_frag(tokens: &mut Tokens) -> Result<String, String> {
    let mut name = match tokens.next() {
        Token::IdentFrag(name) => name.clone(),
        other => {
            return Err(format!(
                "expected identifier, found {}",
                other.to_small_string()
            ));
        }
    };
    if let Some(inverse) = trig_inverse(&name)
        && let Token::SubSup {
            sub: None,
            sup: Some(sup),
        } = tokens.peek()
    {
        if sup == &[Token::Minus, Token::Number("1".into())] {
            name = inverse.into();
        } else if sup == &[Token::Number("2".into())] {
            name += "^2";
        } else {
            return Err(format!("only {name}^2 and {name}^-1 are supported"));
        }
        tokens.next();
    }
    Ok(name)
}

fn parse_nodes_into_name_subscript(nodes: &[Node]) -> Result<String, String> {
    let mut subscript = "".to_string();

    for node in nodes.iter() {
        match node {
            Node::Char(c @ ('0'..='9' | 'a'..='z' | 'A'..='Z')) => subscript.push(*c),
            other => {
                return Err(format!(
                    "name subscript expected letters and digits, found {}",
                    other.to_small_string(),
                ));
            }
        }
    }

    if subscript.is_empty() {
        return Err("name subscript cannot be empty".into());
    }

    Ok(subscript)
}

fn parse_assignment(tokens: &mut Tokens, min_bp: u8) -> Result<(String, Expression), String> {
    let mut identifier = parse_ident_frag(tokens)?;
    if let Token::SubSup {
        sub: Some((sub_nodes, _)),
        sup,
    } = tokens.peek()
    {
        identifier += "_{";
        identifier += &parse_nodes_into_name_subscript(sub_nodes)?;
        identifier += "}";

        if sup.is_some() {
            return Err(format!(
                "expected {}, found '^'",
                Token::Equal.to_small_string()
            ));
        }

        tokens.next();
    }
    tokens.expect(Token::Equal)?;
    let expression = parse_expression(tokens, min_bp)?;
    Ok((identifier, expression))
}

const FOR_PRECEDENCE: (u8, u8) = (7, 8);
const WITH_PRECEDENCE: (u8, u8) = (9, 10);

fn get_prefix_op(token: &Token) -> Option<(OpName, (), u8)> {
    Some(match token {
        Token::Minus => (OpName::Neg, (), 13),
        _ => return None,
    })
}

fn get_postfix_op(token: &Token) -> Option<(OpName, u8, ())> {
    Some(match token {
        Token::Exclamation => (OpName::Fac, 17, ()),
        _ => return None,
    })
}

fn get_infix_op(token: &Token) -> Option<(OpName, u8, u8)> {
    Some(match token {
        Token::Or => (OpName::Or, 1, 2),
        Token::And => (OpName::And, 3, 4),
        Token::Plus => (OpName::Add, 11, 12),
        Token::Minus => (OpName::Sub, 11, 12),
        Token::Asterisk => (OpName::Mul, 15, 16),
        Token::Div => (OpName::Div, 15, 16),
        Token::Cdot => (OpName::Dot, 15, 16),
        Token::Times => (OpName::Cross, 15, 16),
        _ => return None,
    })
}

pub fn parse_tokens_into_expression(
    tokens: &[Token],
    end_token: Token,
) -> Result<Expression, String> {
    let mut tokens = Tokens::new(tokens, end_token.clone());
    let expression = parse_expression(&mut tokens, 0)?;
    tokens.expect(end_token)?;
    Ok(expression)
}

pub fn parse_nodes_into_expression(nodes: &[Node], end_token: Token) -> Result<Expression, String> {
    parse_tokens_into_expression(&flatten(nodes)?, end_token)
}

fn parse_args(
    tokens: &mut Tokens,
    existing_args: Vec<Expression>,
) -> Result<Vec<Expression>, String> {
    tokens.expect(Token::LParen)?;
    let mut args = existing_args;
    let mut first = true;

    while tokens.peek() != &Token::RParen {
        if !first {
            if tokens.peek() != &Token::Comma {
                break;
            }
            tokens.next();
        }
        args.push(parse_expression(tokens, 0)?);
        first = false;
    }

    tokens.expect(Token::RParen)?;
    Ok(args)
}

fn get_comparison_op(token: &Token) -> Option<(ComparisonOperator, u8, u8)> {
    let op = match token {
        Token::Equal => ComparisonOperator::Equal,
        Token::NotEqual => ComparisonOperator::NotEqual,
        Token::Less => ComparisonOperator::Less,
        Token::LessEqual => ComparisonOperator::LessEqual,
        Token::Greater => ComparisonOperator::Greater,
        Token::GreaterEqual => ComparisonOperator::GreaterEqual,
        _ => return None,
    };
    Some((op, 5, 6))
}

fn parse_list(tokens: &mut Tokens, as_index: bool) -> Result<Expression, String> {
    tokens.expect(Token::LBracket)?;
    let mut list = vec![];
    let mut first = true;
    while !matches!(tokens.peek(), Token::RBracket | Token::Ellipsis) {
        if !first {
            if tokens.peek() != &Token::Comma {
                break;
            }
            tokens.next();
            if tokens.peek() == &Token::Ellipsis {
                break;
            }
        }
        list.push(parse_expression(tokens, 0)?);
        if first && matches!(list.first(), Some(Expression::For { .. })) {
            tokens.expect(Token::RBracket)?;
            return Ok(list.pop().unwrap());
        }
        first = false;
    }

    if tokens.peek() == &Token::Ellipsis {
        tokens.next();
        if tokens.peek() == &Token::Comma {
            tokens.next();
        }

        let before_ellipsis = list;
        let mut after_ellipsis = vec![];
        let mut first = true;
        while !matches!(tokens.peek(), Token::RBracket) {
            if !first {
                if tokens.peek() != &Token::Comma {
                    break;
                }
                tokens.next();
            }
            after_ellipsis.push(parse_expression(tokens, 0)?);
            first = false;
        }

        if !as_index && after_ellipsis.is_empty() {
            return Err(if before_ellipsis.is_empty() {
                "range must have an upper and lower bound".into()
            } else {
                format!(
                    "expected expression after {}, found {}",
                    Token::Ellipsis.to_small_string(),
                    tokens.peek().to_small_string()
                )
            });
        }

        tokens.expect(Token::RBracket)?;
        Ok(Expression::ListRange {
            before_ellipsis,
            after_ellipsis,
        })
    } else {
        tokens.expect(Token::RBracket)?;
        Ok(Expression::List(list))
    }
}

fn parse_assignment_list(
    tokens: &mut Tokens,
    min_bp: u8,
) -> Result<Vec<(String, Expression)>, String> {
    let mut assignments = vec![];
    loop {
        assignments.push(parse_assignment(tokens, min_bp)?);
        if tokens.peek() != &Token::Comma {
            break;
        }
        tokens.next();
    }
    Ok(assignments)
}

fn parse_list_comprehension(
    tokens: &mut Tokens,
    body: Expression,
    min_bp: u8,
) -> Result<Expression, String> {
    tokens.expect(Token::For)?;
    Ok(Expression::For {
        body: Box::new(body),
        lists: parse_assignment_list(tokens, min_bp)?,
    })
}

fn parse_piecewise(tokens: &mut Tokens, test: Option<Expression>) -> Result<Expression, String> {
    let test = Box::new(match test {
        Some(test) => test,
        _ => parse_expression(tokens, 0)?,
    });
    let consequent = Box::new(if tokens.peek() == &Token::Colon {
        tokens.next();
        parse_expression(tokens, 0)?
    } else {
        Expression::Number(1.0)
    });
    let alternate = if tokens.peek() == &Token::Comma {
        tokens.next();
        let mut expr = parse_expression(tokens, 0)?;
        if matches!(tokens.peek(), Token::Comma | Token::Colon) {
            expr = parse_piecewise(tokens, Some(expr))?;
        }
        Some(Box::new(expr))
    } else {
        None
    };
    Ok(Expression::Piecewise {
        test,
        consequent,
        alternate,
    })
}
fn unary(operation: OpName, arg: Expression) -> Expression {
    Expression::Op {
        operation,
        args: vec![arg],
    }
}
fn binary(operation: OpName, left: Expression, right: Expression) -> Expression {
    Expression::Op {
        operation,
        args: vec![left, right],
    }
}
fn parse_expression(tokens: &mut Tokens, min_bp: u8) -> Result<Expression, String> {
    while let &Token::Plus = tokens.peek() {
        tokens.next();
    }

    let mut left = {
        if let Some((op, (), r_bp)) = get_prefix_op(tokens.peek()) {
            tokens.next();
            let arg = parse_expression(tokens, r_bp)?;
            unary(op, arg)
        } else {
            match tokens.peek() {
                Token::Number(_) => parse_number(tokens)?,
                Token::IdentFrag(_) => {
                    let name = parse_ident_frag(tokens)?;
                    if allows_no_parentheses(name.strip_suffix("^2").unwrap_or(&name))
                        && tokens.peek() != &Token::LParen
                    {
                        let arg = match tokens.peek() {
                            Token::LBracket => parse_list(tokens, false)?,
                            Token::LPipe => {
                                tokens.next();
                                let arg = parse_expression(tokens, 0)?;
                                tokens.expect(Token::RPipe)?;
                                unary(OpName::Norm, arg)
                            }
                            _ => parse_expression(tokens, get_infix_op(&Token::Plus).unwrap().2)?,
                        };
                        if let Some(name) = name.strip_suffix("^2") {
                            binary(
                                OpName::Pow,
                                Expression::Call {
                                    callee: name.into(),
                                    args: vec![arg],
                                },
                                Expression::Number(2.0),
                            )
                        } else {
                            Expression::Call {
                                callee: name,
                                args: vec![arg],
                            }
                        }
                    } else {
                        Expression::Identifier(name)
                    }
                }
                Token::Frac { num, den } => {
                    let frac = binary(
                        OpName::Div,
                        parse_tokens_into_expression(num, Token::EndOfGroup)?,
                        parse_tokens_into_expression(den, Token::EndOfGroup)?,
                    );
                    tokens.next();
                    frac
                }
                Token::Sqrt { root, arg } => {
                    let arg = parse_tokens_into_expression(arg, Token::EndOfGroup)?;
                    let expr = if let Some(root) = root {
                        binary(
                            OpName::Pow,
                            arg,
                            binary(
                                OpName::Div,
                                Expression::Number(1.0),
                                parse_tokens_into_expression(root, Token::EndOfGroup)?,
                            ),
                        )
                    } else {
                        unary(OpName::Sqrt, arg)
                    };
                    tokens.next();
                    expr
                }
                Token::LParen => {
                    let mut list = parse_args(tokens, vec![])?;
                    match list.len() {
                        0 => return Err("parentheses cannot be empty".into()),
                        1 => list.pop().unwrap(),
                        2 | 3 => Expression::Op {
                            operation: OpName::Point,
                            args: list,
                        },
                        _ => return Err("points may only have 2 or 3 coordinates".into()),
                    }
                }
                Token::LBracket => parse_list(tokens, false)?,
                Token::LPipe => {
                    tokens.next();
                    let arg = parse_expression(tokens, 0)?;
                    tokens.expect(Token::RPipe)?;
                    unary(OpName::Norm, arg)
                }
                Token::LBrace => {
                    tokens.next();
                    let piecewise = if tokens.peek() == &Token::RBrace {
                        Expression::Number(1.0)
                    } else {
                        parse_piecewise(tokens, None)?
                    };
                    tokens.expect(Token::RBrace)?;
                    piecewise
                }
                Token::Sum | Token::Prod => {
                    let kind_token = tokens.next().clone();
                    let kind = match kind_token {
                        Token::Sum => SumProdKind::Sum,
                        Token::Prod => SumProdKind::Prod,
                        _ => unreachable!(),
                    };
                    let sub_sup = tokens.next();
                    let Token::SubSup { sub, sup } = sub_sup else {
                        return Err(format!(
                            r"{} expected lower and upper bounds, found {}",
                            kind_token.to_small_string(),
                            sub_sup.to_small_string()
                        ));
                    };
                    let Some((_, sub)) = sub else {
                        return Err(format!(
                            r"{} expected lower bound",
                            kind_token.to_small_string(),
                        ));
                    };
                    let mut sub_tokens = Tokens::new(sub, Token::EndOfGroup);
                    let (variable, lower_bound) = parse_assignment(&mut sub_tokens, 0)?;
                    sub_tokens.expect(Token::EndOfGroup)?;
                    let Some(sup) = sup else {
                        return Err(format!(
                            r"{} expected upper bound",
                            kind_token.to_small_string()
                        ));
                    };
                    let upper_bound =
                        Box::new(parse_tokens_into_expression(sup, Token::EndOfGroup)?);
                    let body = Box::new(parse_expression(
                        tokens,
                        get_infix_op(&Token::Plus)
                            .expect("'+' should be an operator")
                            .2,
                    )?);
                    Expression::SumProd {
                        kind,
                        variable,
                        lower_bound: Box::new(lower_bound),
                        upper_bound,
                        body,
                    }
                }
                token => {
                    return Err(format!(
                        "expected expression, found {}",
                        token.to_small_string()
                    ));
                }
            }
        }
    };

    loop {
        let ((op, l_bp, r_bp), implicit) = if let Some((op, l_bp, ())) =
            get_postfix_op(tokens.peek())
        {
            if l_bp < min_bp {
                break;
            }

            tokens.next();
            left = unary(op, left);
            continue;
        } else if let Some(info) = get_infix_op(tokens.peek()) {
            (info, false)
        } else if let Some((_op, l_bp, _r_bp)) = get_comparison_op(tokens.peek()) {
            if l_bp < min_bp {
                break;
            }

            let mut operands = vec![left];
            let mut operators = vec![];

            while let Some((op, _l_bp, r_bp)) = get_comparison_op(tokens.peek()) {
                tokens.next();
                operators.push(op);
                operands.push(parse_expression(tokens, r_bp)?);
            }

            assert!(!operators.is_empty());
            assert_eq!(operands.len(), operators.len() + 1);
            left = Expression::ChainedComparison(ChainedComparison {
                operands,
                operators,
            });
            continue;
        } else {
            match tokens.peek() {
                Token::SubSup { sub, sup } => {
                    if let Some((sub, _)) = sub {
                        let subscript = parse_nodes_into_name_subscript(sub)?;
                        match left {
                            Expression::Identifier(ref mut name) => {
                                *name += "_{";
                                name.push_str(&subscript);
                                *name += "}";
                            }
                            _ => return Err("only identifiers may have subscripts".into()),
                        }
                    }

                    if let Some(sup) = sup {
                        left = binary(
                            OpName::Pow,
                            left,
                            parse_tokens_into_expression(sup, Token::EndOfGroup)?,
                        )
                    }

                    tokens.next();
                    continue;
                }
                Token::LBracket => {
                    left = binary(
                        OpName::Index,
                        left,
                        match parse_list(tokens, true)? {
                            Expression::List(list) if list.is_empty() => {
                                return Err("square brackets cannot be empty".into());
                            }
                            Expression::List(mut list) if list.len() == 1 => list.pop().unwrap(),
                            other => other,
                        },
                    );
                    continue;
                }
                Token::LParen if matches!(left, Expression::Identifier(_)) => {
                    let Expression::Identifier(callee) = left else {
                        unreachable!();
                    };
                    tokens.next();
                    let mut args = vec![];

                    while tokens.peek() != &Token::RParen {
                        args.push(parse_expression(tokens, 0)?);
                        if tokens.peek() != &Token::Comma {
                            break;
                        }
                        tokens.next();
                    }

                    tokens.expect(Token::RParen)?;
                    left = if let Some(callee) = callee.strip_suffix("^2") {
                        binary(
                            OpName::Pow,
                            Expression::Call {
                                callee: callee.into(),
                                args,
                            },
                            Expression::Number(2.0),
                        )
                    } else {
                        Expression::CallOrMultiply { callee, args }
                    };
                    continue;
                }
                Token::Sqrt { .. }
                | Token::Frac { .. }
                | Token::LParen
                | Token::LBrace
                | Token::LPipe
                | Token::Sum
                | Token::Prod
                | Token::Int
                | Token::Log
                | Token::IdentFrag(_)
                | Token::Number(_) => (
                    get_infix_op(&Token::Asterisk).expect("'*' should be an infix operator"),
                    true,
                ),
                Token::Dot => {
                    tokens.next();
                    let callee = parse_ident_frag(tokens)?;
                    left = match callee.as_str() {
                        "x" => unary(OpName::PointX, left),
                        "y" => unary(OpName::PointY, left),
                        "z" => unary(OpName::PointZ, left),
                        "r" => unary(OpName::ColorR, left),
                        "g" => unary(OpName::ColorG, left),
                        "b" => unary(OpName::ColorB, left),
                        _ => {
                            let mut args = vec![left];
                            if tokens.peek() == &Token::LParen {
                                args = parse_args(tokens, args)?;
                            }
                            if let Some(callee) = callee.strip_suffix("^2") {
                                binary(
                                    OpName::Pow,
                                    Expression::Call {
                                        callee: callee.into(),
                                        args,
                                    },
                                    Expression::Number(2.0),
                                )
                            } else {
                                Expression::Call { callee, args }
                            }
                        }
                    };
                    continue;
                }
                Token::For => {
                    let (l_bp, r_bp) = FOR_PRECEDENCE;

                    if l_bp < min_bp {
                        break;
                    }

                    left = parse_list_comprehension(tokens, left, r_bp)?;
                    continue;
                }
                Token::With => {
                    let (l_bp, r_bp) = WITH_PRECEDENCE;

                    if l_bp < min_bp {
                        break;
                    }

                    tokens.expect(Token::With)?;
                    left = Expression::With {
                        body: Box::new(left),
                        substitutions: parse_assignment_list(tokens, r_bp)?,
                    };
                    continue;
                }
                _ => break,
            }
        };

        if l_bp < min_bp {
            break;
        }

        if !implicit {
            tokens.next();
        }

        let right = parse_expression(tokens, r_bp)?;
        left = binary(op, left, right);
    }

    Ok(left)
}

pub fn parse_standalone_expression(nodes: &[Node]) -> Result<Expression, String> {
    let tokens = flatten(nodes)?;
    let mut tokens = Tokens::new(&tokens, Token::EndOfInput);
    let expression = parse_expression(&mut tokens, 0)?;
    tokens.expect(Token::EndOfInput)?;
    Ok(expression)
}

pub fn parse_statement(nodes: &[Node]) -> Result<Statement, String> {
    let tokens = flatten(nodes)?;
    let mut tokens = Tokens::new(&tokens, Token::EndOfInput);
    let statement = parse_statement_from_tokens(&mut tokens)?;
    tokens.expect(Token::EndOfInput)?;
    Ok(statement)
}

fn parse_statement_from_tokens(tokens: &mut Tokens) -> Result<Statement, String> {
    let mut expression = parse_expression(tokens, 0)?;

    if let Expression::ChainedComparison(chain) = &mut expression
        && chain.operators.len() == 1
        && chain.operators[0] == ComparisonOperator::Equal
    {
        match &chain.operands[0] {
            Expression::Identifier(name) => {
                return Ok(Statement::Assignment {
                    name: name.clone(),
                    value: chain.operands.pop().unwrap(),
                });
            }
            Expression::CallOrMultiply { callee, args } => {
                if let Some(parameters) = args
                    .iter()
                    .map(|a| match a {
                        Expression::Identifier(name) => Some(name),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
                {
                    return Ok(Statement::FunctionDeclaration {
                        name: callee.clone(),
                        parameters: parameters.iter().map(|&p| p.clone()).collect(),
                        body: chain.operands.pop().unwrap(),
                    });
                }
            }
            _ => {}
        }
    }

    Ok(Statement::Expression(expression))
}

#[cfg(test)]
mod tests {
    use crate::latex_tree::Node;

    use super::*;
    use ComparisonOperator::*;
    use Expression::{
        Call, CallOrMultiply as CallMull, For, Identifier as Id, List, ListRange, Number as Num,
        Piecewise, SumProd, With,
    };
    use OpName::*;
    use Statement as Ele;
    use SumProdKind::*;
    use Token as T;
    use pretty_assertions::assert_eq;

    fn bx<T>(x: T) -> Box<T> {
        x.into()
    }

    #[test]
    fn number() {
        let tokens = [T::Number("5".into())];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(parse_number(&mut tokens), Ok(Num(5.0)));
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn identifier() {
        let tokens = [T::IdentFrag("poo".into())];
        let mut tokens = Tokens::new(&tokens, Token::EndOfGroup);
        assert_eq!(parse_ident_frag(&mut tokens), Ok("poo".into()));
        assert_eq!(tokens.next(), &Token::EndOfGroup);
    }

    #[test]
    fn very_basic_expressions() {
        let tokens = [T::Number("1".into())];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(parse_expression(&mut tokens, 0), Ok(Num(1.0)));
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [T::IdentFrag("yo".into())];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(parse_expression(&mut tokens, 0), Ok(Id("yo".into())));
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn binary_operations() {
        let tokens = [
            T::Number("1".into()),
            T::Plus,
            T::Number("2".into()),
            T::Asterisk,
            T::Number("3".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(Add, Num(1.0), binary(Mul, Num(2.0), Num(3.0))))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::Number("1".into()),
            T::Times,
            T::Number("2".into()),
            T::Minus,
            T::Number("3".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(Sub, binary(Cross, Num(1.0), Num(2.0)), Num(3.0)))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [T::Number("1".into()), T::Plus];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("expected expression, found end of input".into())
        );
    }

    #[test]
    fn prefix_operations() {
        let tokens = [
            T::Plus,
            T::Minus,
            T::Plus,
            T::Minus,
            T::Plus,
            T::IdentFrag("j".into()),
            T::Asterisk,
            T::Number("3".into()),
            T::Exclamation,
            T::Exclamation,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(unary(
                Neg,
                unary(
                    Neg,
                    binary(Mul, Id("j".into()), unary(Fac, unary(Fac, Num(3.0))))
                )
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn paren() {
        let tokens = [
            T::Number("1".into()),
            T::Cdot,
            T::LParen,
            T::Number("2".into()),
            T::Minus,
            T::Number("3".into()),
            T::RParen,
            T::Exclamation,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Dot,
                Num(1.0),
                unary(Fac, binary(Sub, Num(2.0), Num(3.0)))
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn mismatched_paren() {
        let tokens = [
            T::Number("1".into()),
            T::Cdot,
            T::LParen,
            T::Number("2".into()),
            T::Minus,
            T::Number("3".into()),
            T::Exclamation,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("expected ')', found end of input".to_string())
        );
    }

    #[test]
    fn frac() {
        let tokens = [
            T::Number("1".into()),
            T::Cdot,
            T::Frac {
                num: vec![T::Number("2.3".into())],
                den: vec![T::Number("4".into())],
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(Dot, Num(1.0), binary(Div, Num(2.3), Num(4.0))))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn sqrt() {
        let tokens = [T::Sqrt {
            root: None,
            arg: vec![T::Number("4".into())],
        }];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(parse_expression(&mut tokens, 0), Ok(unary(Sqrt, Num(4.0))));
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [T::Sqrt {
            root: Some(vec![T::Number("3".into())]),
            arg: vec![T::Number("4".into())],
        }];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(Pow, Num(4.0), binary(Div, Num(1.0), Num(3.0))))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn sup() {
        let tokens = [
            T::Number("1".into()),
            T::SubSup {
                sub: None,
                sup: Some(vec![
                    T::Number("2".into()),
                    T::SubSup {
                        sub: None,
                        sup: Some(vec![T::Number("3".into())]),
                    },
                ]),
            },
            T::SubSup {
                sub: None,
                sup: Some(vec![T::IdentFrag("asdf".into())]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Pow,
                binary(Pow, Num(1.0), binary(Pow, Num(2.0), Num(3.0))),
                Id("asdf".into())
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn sub_sup() {
        let tokens = [
            T::IdentFrag("a".into()),
            T::SubSup {
                sub: Some((
                    &[Node::Char('b'), Node::Char('c')],
                    vec![T::IdentFrag("bc".into())],
                )),
                sup: None,
            },
            T::Asterisk,
            T::IdentFrag("n".into()),
            T::SubSup {
                sub: Some((
                    &[Node::Char('d'), Node::Char('6')],
                    vec![T::IdentFrag("d".into()), T::Number("6".into())],
                )),
                sup: Some(vec![T::IdentFrag("e".into())]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Mul,
                Id("a_{bc}".into()),
                binary(Pow, Id("n_{d6}".into()), Id("e".into()))
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn bad_sub() {
        let tokens = [
            T::IdentFrag("a".into()),
            T::SubSup {
                sub: Some((
                    &[Node::Char('b'), Node::Char(' '), Node::Char('c')],
                    vec![T::IdentFrag("b".into()), T::IdentFrag("c".into())],
                )),
                sup: Some(vec![]),
            },
            T::Asterisk,
            T::IdentFrag("n".into()),
            T::SubSup {
                sub: Some((
                    &[Node::Char('d'), Node::Char('6')],
                    vec![T::IdentFrag("d".into()), T::Number("6".into())],
                )),
                sup: Some(vec![T::IdentFrag("e".into())]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("name subscript expected letters and digits, found ' '".into())
        );

        let tokens = [
            T::Number("4".into()),
            T::SubSup {
                sub: Some((
                    &[Node::Char('b'), Node::Char('j'), Node::Char('c')],
                    vec![Token::IdentFrag("bjc".into())],
                )),
                sup: Some(vec![]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("only identifiers may have subscripts".into())
        );
    }

    #[test]
    fn implicit_multiplication() {
        let tokens = [
            T::IdentFrag("a".into()),
            T::IdentFrag("b".to_string()),
            T::Plus,
            T::Number("3".into()),
            T::LParen,
            T::IdentFrag("c".into()),
            T::Comma,
            T::IdentFrag("pi".into()),
            T::Comma,
            T::IdentFrag("e".into()),
            T::RParen,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Add,
                binary(Mul, Id("a".into()), Id("b".into())),
                binary(
                    Mul,
                    Num(3.0),
                    Expression::Op {
                        operation: Point,
                        args: vec![Id("c".into()), Id("pi".into()), Id("e".into())]
                    }
                )
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn call_or_multiply() {
        let tokens = [
            T::IdentFrag("a".into()),
            T::LParen,
            T::Number("6".into()),
            T::Comma,
            T::IdentFrag("b".into()),
            T::RParen,
            T::Number("3".into()),
            T::IdentFrag("k".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Mul,
                binary(
                    Mul,
                    CallMull {
                        callee: "a".into(),
                        args: vec![Num(6.0), Id("b".into())]
                    },
                    Num(3.0)
                ),
                Id("k".into())
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn trig_exponent() {
        let tokens = [
            T::IdentFrag("a".into()),
            T::IdentFrag("sin".into()),
            T::SubSup {
                sub: None,
                sup: Some(vec![T::Minus, T::Number("1".into())]),
            },
            T::Number("5".into()),
            T::IdentFrag("x".into()),
            T::Plus,
            T::IdentFrag("arctan".into()),
            T::SubSup {
                sub: None,
                sup: Some(vec![T::Number("2".into())]),
            },
            T::Minus,
            T::Number("3".into()),
            T::Plus,
            T::IdentFrag("sin".into()),
            T::SubSup {
                sub: None,
                sup: Some(vec![T::Number("2".into())]),
            },
            T::LParen,
            T::Number("9".into()),
            T::RParen,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Add,
                binary(
                    Add,
                    binary(
                        Mul,
                        Id("a".into()),
                        Call {
                            callee: "arcsin".into(),
                            args: vec![binary(Mul, Num(5.0), Id("x".into()))]
                        }
                    ),
                    binary(
                        Pow,
                        Call {
                            callee: "arctan".into(),
                            args: vec![unary(Neg, Num(3.0))]
                        },
                        Num(2.0)
                    )
                ),
                binary(
                    Pow,
                    Call {
                        callee: "sin".into(),
                        args: vec![Num(9.0)]
                    },
                    Num(2.0)
                )
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn point() {
        let tokens = [
            T::LParen,
            T::Number("6".into()),
            T::Comma,
            T::IdentFrag("b".into()),
            T::RParen,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(Point, Num(6.0), Id("b".into())))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn empty_paren() {
        let tokens = [T::LParen, T::RParen];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("parentheses cannot be empty".into())
        );
    }

    #[test]
    fn too_many_coordinates() {
        let tokens = [
            T::LParen,
            T::Number("6".into()),
            T::Comma,
            T::IdentFrag("b".into()),
            T::Comma,
            T::IdentFrag("b".into()),
            T::Comma,
            T::IdentFrag("c".into()),
            T::RParen,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("points may only have 2 or 3 coordinates".into())
        );
    }

    #[test]
    fn list() {
        let tokens = [
            T::LBracket,
            T::Number("6".into()),
            T::Comma,
            T::IdentFrag("b".into()),
            T::LParen,
            T::RParen,
            T::Comma,
            T::IdentFrag("b".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(List(vec![
                Num(6.0),
                CallMull {
                    callee: "b".into(),
                    args: vec![]
                },
                Id("b".into())
            ]))
        );

        let tokens = [T::LBracket, T::RBracket, T::Number("5".into())];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(Mul, List(vec![]), Num(5.0)))
        );
    }

    #[test]
    fn index() {
        let tokens = [
            T::LBracket,
            T::Number("6".into()),
            T::Comma,
            T::IdentFrag("b".into()),
            T::LParen,
            T::RParen,
            T::Comma,
            T::IdentFrag("b".into()),
            T::RBracket,
            T::LBracket,
            T::Number("5".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Index,
                List(vec![
                    Num(6.0),
                    CallMull {
                        callee: "b".into(),
                        args: vec![]
                    },
                    Id("b".into())
                ]),
                Num(5.0)
            ))
        );

        let tokens = [
            T::IdentFrag("L".into()),
            T::LBracket,
            T::Number("5".into()),
            T::Comma,
            T::Number("4".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Index,
                Id("L".into()),
                List(vec![Num(5.0), Num(4.0)])
            ))
        );

        let tokens = [T::IdentFrag("L".into()), T::LBracket, T::RBracket];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("square brackets cannot be empty".into())
        );
    }

    #[test]
    fn list_range() {
        let tokens = [
            T::LBracket,
            T::Number("1".into()),
            T::Comma,
            T::IdentFrag("a".into()),
            T::SubSup {
                sub: Some((&[Node::Char('2')], vec![T::Number("2".into())])),
                sup: None,
            },
            T::Plus,
            T::Number("3".into()),
            T::Ellipsis,
            T::Number("4".into()),
            T::Comma,
            T::Number("5".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(ListRange {
                before_ellipsis: vec![Num(1.0), binary(Add, Id("a_{2}".into()), Num(3.0))],
                after_ellipsis: vec![Num(4.0), Num(5.0)]
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::LBracket,
            T::Number("1".into()),
            T::Comma,
            T::IdentFrag("a".into()),
            T::SubSup {
                sub: Some((&[Node::Char('2')], vec![T::Number("2".into())])),
                sup: None,
            },
            T::Plus,
            T::Number("3".into()),
            T::Comma,
            T::Ellipsis,
            T::Number("4".into()),
            T::Comma,
            T::Number("5".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(ListRange {
                before_ellipsis: vec![Num(1.0), binary(Add, Id("a_{2}".into()), Num(3.0))],
                after_ellipsis: vec![Num(4.0), Num(5.0)]
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::IdentFrag("L".into()),
            T::LBracket,
            T::Number("1".into()),
            T::Comma,
            T::IdentFrag("a".into()),
            T::SubSup {
                sub: Some((&[Node::Char('2')], vec![T::Number("2".into())])),
                sup: None,
            },
            T::Plus,
            T::Number("3".into()),
            T::Comma,
            T::Ellipsis,
            T::Comma,
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Index,
                Id("L".into()),
                ListRange {
                    before_ellipsis: vec![Num(1.0), binary(Add, Id("a_{2}".into()), Num(3.0))],
                    after_ellipsis: vec![]
                }
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::LBracket,
            T::Number("1".into()),
            T::Comma,
            T::IdentFrag("a".into()),
            T::SubSup {
                sub: Some((&[Node::Char('2')], vec![T::Number("2".into())])),
                sup: None,
            },
            T::Plus,
            T::Number("3".into()),
            T::Comma,
            T::Ellipsis,
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("expected expression after '...', found ']'".into())
        );

        let tokens = [
            T::LBracket,
            T::Ellipsis,
            T::Number("1".into()),
            T::Comma,
            T::IdentFrag("a".into()),
            T::SubSup {
                sub: Some((&[Node::Char('2')], vec![T::Number("2".into())])),
                sup: None,
            },
            T::Plus,
            T::Number("3".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(ListRange {
                before_ellipsis: vec![],
                after_ellipsis: vec![Num(1.0), binary(Add, Id("a_{2}".into()), Num(3.0))],
            })
        );

        let tokens = [T::LBracket, T::Ellipsis, T::Number("7".into()), T::RBracket];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(ListRange {
                before_ellipsis: vec![],
                after_ellipsis: vec![Num(7.0)]
            })
        );

        let tokens = [
            T::LBracket,
            T::Ellipsis,
            T::Number("7".into()),
            T::Comma,
            T::Number("8".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(ListRange {
                before_ellipsis: vec![],
                after_ellipsis: vec![Num(7.0), Num(8.0)]
            })
        );

        let tokens = [T::LBracket, T::Ellipsis, T::RBracket];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("range must have an upper and lower bound".into())
        );

        let tokens = [
            T::IdentFrag("L".into()),
            T::LBracket,
            T::Ellipsis,
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Index,
                Id("L".into()),
                ListRange {
                    before_ellipsis: vec![],
                    after_ellipsis: vec![]
                }
            ))
        );
    }

    #[test]
    fn no_trailing_commas() {
        let tokens = [
            T::LBracket,
            T::Number("6".into()),
            T::Comma,
            T::IdentFrag("b".into()),
            T::LParen,
            T::RParen,
            T::Comma,
            T::IdentFrag("b".into()),
            T::Comma,
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("expected expression, found ']'".into())
        );

        let tokens = [
            T::LParen,
            T::Number("1".into()),
            T::Comma,
            T::Number("2".into()),
            T::Comma,
            T::RParen,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("expected expression, found ')'".into())
        );
    }

    #[test]
    fn abs() {
        let tokens = [
            T::Number("6".into()),
            T::LPipe,
            T::IdentFrag("b".into()),
            T::RPipe,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(Mul, Num(6.0), unary(Norm, Id("b".into()))))
        );
    }

    #[test]
    fn chained_comparison() {
        let tokens = [
            T::Number("1.0".into()),
            T::LessEqual,
            T::Number("2.0".into()),
            T::GreaterEqual,
            T::Number("3.0".into()),
            T::Less,
            T::Number("5.0".into()),
            T::NotEqual,
            T::Number("6.0".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(Expression::ChainedComparison(ChainedComparison {
                operands: vec![Num(1.0), Num(2.0), Num(3.0), Num(5.0), Num(6.0)],
                operators: vec![LessEqual, GreaterEqual, Less, NotEqual]
            }))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn list_filter() {
        let tokens = [
            T::IdentFrag("L".into()),
            T::LBracket,
            T::Number("1".into()),
            T::LessEqual,
            T::Number("2".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Index,
                Id("L".into()),
                Expression::ChainedComparison(ChainedComparison {
                    operands: vec![Num(1.0), Num(2.0)],
                    operators: vec![LessEqual]
                })
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::LBracket,
            T::Number("1".into()),
            T::LessEqual,
            T::Number("2".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(List(vec![Expression::ChainedComparison(
                ChainedComparison {
                    operands: vec![Num(1.0), Num(2.0)],
                    operators: vec![LessEqual]
                }
            )]))
        );
    }

    #[test]
    fn piecewise() {
        let tokens = [T::LBrace, T::RBrace];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(parse_expression(&mut tokens, 0), Ok(Num(1.0)));
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [T::LBrace, T::IdentFrag("a".into()), T::RBrace];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(Piecewise {
                test: bx(Id("a".into())),
                consequent: bx(Num(1.0)),
                alternate: None
            })
        );

        let tokens = [
            T::LBrace,
            T::Number("1".into()),
            T::Less,
            T::Number("2".into()),
            T::RBrace,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(Piecewise {
                test: Expression::ChainedComparison(ChainedComparison {
                    operands: vec![Num(1.0), Num(2.0)],
                    operators: vec![Less]
                })
                .into(),
                consequent: Num(1.0).into(),
                alternate: None
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::LBrace,
            T::Number("1".into()),
            T::Less,
            T::Number("2".into()),
            T::Colon,
            T::RBrace,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err("expected expression, found '}'".into())
        );

        let tokens = [
            T::LBrace,
            T::Number("1".into()),
            T::Less,
            T::Number("2".into()),
            T::Colon,
            T::Number("3".into()),
            T::RBrace,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(Piecewise {
                test: Expression::ChainedComparison(ChainedComparison {
                    operands: vec![Num(1.0), Num(2.0)],
                    operators: vec![Less]
                })
                .into(),
                consequent: Num(3.0).into(),
                alternate: None
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::LBrace,
            T::Number("1".into()),
            T::Less,
            T::Number("2".into()),
            T::Comma,
            T::Number("3".into()),
            T::Equal,
            T::Number("4".into()),
            T::Equal,
            T::Number("5".into()),
            T::Colon,
            T::Number("6".into()),
            T::Comma,
            T::Number("7".into()),
            T::RBrace,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(Piecewise {
                test: Expression::ChainedComparison(ChainedComparison {
                    operands: vec![Num(1.0), Num(2.0)],
                    operators: vec![Less]
                })
                .into(),
                consequent: Num(1.0).into(),
                alternate: Some(
                    Piecewise {
                        test: Expression::ChainedComparison(ChainedComparison {
                            operands: vec![Num(3.0), Num(4.0), Num(5.0)],
                            operators: vec![Equal, Equal]
                        })
                        .into(),
                        consequent: Num(6.0).into(),
                        alternate: Some(Num(7.0).into())
                    }
                    .into()
                )
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn point_coordinate_access() {
        let tokens = [
            T::IdentFrag("p".into()),
            T::Dot,
            T::IdentFrag("x".into()),
            T::Plus,
            T::IdentFrag("p".into()),
            T::Dot,
            T::IdentFrag("y".into()),
            T::Plus,
            T::IdentFrag("p".into()),
            T::Dot,
            T::IdentFrag("z".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Add,
                binary(
                    Add,
                    unary(PointX, Id("p".into())),
                    unary(PointY, Id("p".into())),
                ),
                unary(PointZ, Id("p".into()))
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn color_coordinate_access() {
        let tokens = [
            T::IdentFrag("c".into()),
            T::Dot,
            T::IdentFrag("r".into()),
            T::Plus,
            T::IdentFrag("c".into()),
            T::Dot,
            T::IdentFrag("g".into()),
            T::Plus,
            T::IdentFrag("c".into()),
            T::Dot,
            T::IdentFrag("b".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Add,
                binary(
                    Add,
                    unary(ColorR, Id("c".into())),
                    unary(ColorG, Id("c".into())),
                ),
                unary(ColorB, Id("c".into()))
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn dot_call() {
        let tokens = [
            T::IdentFrag("a".into()),
            T::Dot,
            T::IdentFrag("max".into()),
            T::Plus,
            T::IdentFrag("b".into()),
            T::Dot,
            T::IdentFrag("max".into()),
            T::LParen,
            T::RParen,
            T::Plus,
            T::IdentFrag("c".into()),
            T::Dot,
            T::IdentFrag("join".into()),
            T::LParen,
            T::Number("1".into()),
            T::Comma,
            T::Number("2".into()),
            T::RParen,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Add,
                binary(
                    Add,
                    Call {
                        callee: "max".into(),
                        args: vec![Id("a".into())]
                    },
                    Call {
                        callee: "max".into(),
                        args: vec![Id("b".into())]
                    }
                ),
                Call {
                    callee: "join".into(),
                    args: vec![Id("c".into()), Num(1.0), Num(2.0)]
                }
            ))
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn sum_prod() {
        let tokens = [T::Sum];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"'\sum' expected lower and upper bounds, found end of input".into())
        );

        let tokens = [
            T::Sum,
            T::SubSup {
                sub: Some((&[], vec![])),
                sup: None,
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"expected identifier, found end of group".into())
        );

        let tokens = [
            T::Prod,
            T::SubSup {
                sub: None,
                sup: Some(vec![]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"'\prod' expected lower bound".into())
        );

        let tokens = [
            T::Sum,
            T::SubSup {
                sub: Some((&[Node::Char('5')], vec![T::Number("5".into())])),
                sup: Some(vec![]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"expected identifier, found '5'".into())
        );

        let tokens = [
            T::Prod,
            T::SubSup {
                sub: Some((&[Node::Char('n')], vec![T::IdentFrag("n".into())])),
                sup: Some(vec![]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"expected '=', found end of group".into())
        );

        let tokens = [
            T::Sum,
            T::SubSup {
                sub: Some((
                    &[Node::Char('n'), Node::Char('=')],
                    vec![T::IdentFrag("n".into()), T::Equal],
                )),
                sup: Some(vec![]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"expected expression, found end of group".into())
        );

        let tokens = [
            T::Prod,
            T::SubSup {
                sub: Some((
                    &[Node::Char('n'), Node::Char('='), Node::Char('1')],
                    vec![T::IdentFrag("n".into()), T::Equal, T::Number("1".into())],
                )),
                sup: Some(vec![]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"expected expression, found end of group".into())
        );

        let tokens = [
            T::Sum,
            T::SubSup {
                sub: Some((
                    &[
                        Node::Char('n'),
                        Node::Char('='),
                        Node::Char('1'),
                        Node::Char('='),
                    ],
                    vec![
                        T::IdentFrag("n".into()),
                        T::Equal,
                        T::Number("1".into()),
                        T::Equal,
                    ],
                )),
                sup: Some(vec![]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"expected expression, found end of group".into())
        );

        let tokens = [
            T::Prod,
            T::SubSup {
                sub: Some((
                    &[Node::Char('n'), Node::Char('='), Node::Char('1')],
                    vec![T::IdentFrag("n".into()), T::Equal, T::Number("1".into())],
                )),
                sup: Some(vec![T::Number("9".into())]),
            },
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Err(r"expected expression, found end of input".into())
        );

        let tokens = [
            T::Prod,
            T::SubSup {
                sub: Some((
                    &[Node::Char('n'), Node::Char('='), Node::Char('1')],
                    vec![T::IdentFrag("n".into()), T::Equal, T::Number("1".into())],
                )),
                sup: Some(vec![T::Number("9".into())]),
            },
            T::Number("5".into()),
            T::IdentFrag("n".into()),
            T::Plus,
            T::Number("6".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(binary(
                Add,
                SumProd {
                    kind: Prod,
                    variable: "n".into(),
                    lower_bound: Num(1.0).into(),
                    upper_bound: Num(9.0).into(),
                    body: binary(Mul, Num(5.0), Id("n".into())).into()
                },
                Num(6.0)
            ))
        );
    }

    #[test]
    fn with_for() {
        let tokens = [
            T::IdentFrag("a".into()),
            T::With,
            T::IdentFrag("a".into()),
            T::Equal,
            T::Number("4".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(With {
                body: Id("a".into()).into(),
                substitutions: vec![("a".into(), Num(4.0))],
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::IdentFrag("a".into()),
            T::Plus,
            T::Number("7".into()),
            T::With,
            T::IdentFrag("a".into()),
            T::Equal,
            T::Number("4".into()),
            T::Plus,
            T::LBracket,
            T::IdentFrag("c".into()),
            T::For,
            T::IdentFrag("c".into()),
            T::SubSup {
                sub: Some((&[Node::Char('4')], vec![T::Number("4".into())])),
                sup: None,
            },
            T::Equal,
            T::Number("2".into()),
            T::Comma,
            T::IdentFrag("d".into()),
            T::Equal,
            T::Number("6".into()),
            T::RBracket,
            T::Comma,
            T::IdentFrag("b".into()),
            T::Equal,
            T::Number("5".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(With {
                body: binary(Add, Id("a".into()), Num(7.0)).into(),
                substitutions: vec![
                    (
                        "a".into(),
                        binary(
                            Add,
                            Num(4.0),
                            For {
                                body: Id("c".into()).into(),
                                lists: vec![("c_{4}".into(), Num(2.0)), ("d".into(), Num(6.0))],
                            }
                        )
                    ),
                    ("b".into(), Num(5.0))
                ],
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::IdentFrag("a".into()),
            T::With,
            T::IdentFrag("a".into()),
            T::Equal,
            T::Number("3".into()),
            T::For,
            T::IdentFrag("b".into()),
            T::Equal,
            T::LBracket,
            T::Number("5".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(For {
                body: With {
                    body: Id("a".into()).into(),
                    substitutions: vec![("a".into(), Num(3.0))],
                }
                .into(),
                lists: vec![("b".into(), List(vec![Num(5.0)]))],
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);

        let tokens = [
            T::IdentFrag("a".into()),
            T::Plus,
            T::IdentFrag("b".into()),
            T::For,
            T::IdentFrag("b".into()),
            T::Equal,
            T::LBracket,
            T::Number("5".into()),
            T::RBracket,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(For {
                body: binary(Add, Id("a".into()), Id("b".into())).into(),
                lists: vec![("b".into(), List(vec![Num(5.0)]))],
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn ele_assignment() {
        let tokens = [
            T::IdentFrag("c".into()),
            T::Equal,
            T::LParen,
            T::Number("1.18".into()),
            T::Comma,
            T::Number("3.78".into()),
            T::RParen,
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_statement_from_tokens(&mut tokens),
            Ok(Ele::Assignment {
                name: "c".into(),
                value: binary(Point, Num(1.18), Num(3.78))
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn ele_function_declaration() {
        let tokens = [
            T::IdentFrag("f".into()),
            T::SubSup {
                sub: Some((&[Node::Char('4')], vec![T::Number("4".into())])),
                sup: None,
            },
            T::LParen,
            T::IdentFrag("x".into()),
            T::Comma,
            T::IdentFrag("y".into()),
            T::RParen,
            T::Equal,
            T::IdentFrag("x".into()),
            T::SubSup {
                sub: None,
                sup: Some(vec![T::Number("2".into())]),
            },
            T::IdentFrag("y".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_statement_from_tokens(&mut tokens),
            Ok(Ele::FunctionDeclaration {
                name: "f_{4}".into(),
                parameters: vec!["x".into(), "y".into()],
                body: binary(Mul, binary(Pow, Id("x".into()), Num(2.0)), Id("y".into()))
            })
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn ele_relation() {
        let tokens = [
            T::IdentFrag("f".into()),
            T::SubSup {
                sub: Some((&[Node::Char('4')], vec![T::Number("4".into())])),
                sup: None,
            },
            T::LParen,
            T::IdentFrag("x".into()),
            T::Comma,
            T::IdentFrag("y".into()),
            T::RParen,
            T::Less,
            T::IdentFrag("x".into()),
            T::SubSup {
                sub: None,
                sup: Some(vec![T::Number("2".into())]),
            },
            T::IdentFrag("y".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_statement_from_tokens(&mut tokens),
            Ok(Ele::Expression(Expression::ChainedComparison(
                ChainedComparison {
                    operands: vec![
                        CallMull {
                            callee: "f_{4}".into(),
                            args: vec![Id("x".into()), Id("y".into())],
                        },
                        binary(Mul, binary(Pow, Id("x".into()), Num(2.0),), Id("y".into()),),
                    ],
                    operators: vec![Less],
                }
            ))),
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn ele_expression() {
        let tokens = [
            T::IdentFrag("f".into()),
            T::SubSup {
                sub: Some((&[Node::Char('4')], vec![T::Number("4".into())])),
                sup: None,
            },
            T::LParen,
            T::IdentFrag("x".into()),
            T::Comma,
            T::IdentFrag("y".into()),
            T::RParen,
            T::Plus,
            T::IdentFrag("x".into()),
            T::SubSup {
                sub: None,
                sup: Some(vec![T::Number("2".into())]),
            },
            T::IdentFrag("y".into()),
        ];
        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_statement_from_tokens(&mut tokens),
            Ok(Ele::Expression(binary(
                Add,
                CallMull {
                    callee: "f_{4}".into(),
                    args: vec![Id("x".into()), Id("y".into())],
                },
                binary(Mul, binary(Pow, Id("x".into()), Num(2.0),), Id("y".into()),),
            ))),
        );
        assert_eq!(tokens.next(), &T::EndOfInput);
    }

    #[test]
    fn bools_as_exprs() {
        let tokens = [
            T::IdentFrag("a".into()),
            T::Equal,
            T::LParen,
            T::Number("3".into()),
            T::Equal,
            T::Number("4".into()),
            T::RParen,
        ];

        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_statement_from_tokens(&mut tokens),
            Ok(Ele::Assignment {
                name: "a".into(),
                value: Expression::ChainedComparison(ChainedComparison {
                    operands: vec![Num(3.0), Num(4.0)],
                    operators: vec![Equal]
                })
            }),
        );
        tokens.expect(T::EndOfInput).unwrap();

        let tokens = [
            T::LBrace,
            T::IdentFrag("a".into()),
            T::Colon,
            T::Number("1".into()),
            T::Comma,
            T::Number("2".into()),
            T::RBrace,
        ];

        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(Piecewise {
                test: bx(Id("a".into())),
                consequent: bx(Num(1.0)),
                alternate: Some(bx(Num(2.0))),
            }),
        );
        tokens.expect(T::EndOfInput).unwrap();

        let tokens = [
            T::LBracket,
            T::IdentFrag("a".into()),
            T::Comma,
            T::Number("1".into()),
            T::Less,
            T::Number("2".into()),
            T::Comma,
            T::Number("3".into()),
            T::Greater,
            T::Number("4".into()),
            T::Equal,
            T::Number("5".into()),
            T::RBracket,
        ];

        let mut tokens = Tokens::new(&tokens, T::EndOfInput);
        assert_eq!(
            parse_expression(&mut tokens, 0),
            Ok(List(vec![
                Id("a".into()),
                Expression::ChainedComparison(ChainedComparison {
                    operands: vec![Num(1.0), Num(2.0)],
                    operators: vec![Less]
                }),
                Expression::ChainedComparison(ChainedComparison {
                    operands: vec![Num(3.0), Num(4.0), Num(5.0)],
                    operators: vec![Greater, Equal]
                }),
            ])),
        );
        tokens.expect(T::EndOfInput).unwrap();
    }
}
