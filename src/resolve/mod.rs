use std::{borrow::Cow, collections::HashMap, future::Future, sync::Arc};

use futures::{
    stream::{self, BoxStream},
    StreamExt, TryStreamExt,
};
use pathlink::Link;
use safecast::{CastInto, TryCastFrom};
use tc_error::{TCError, TCResult};
use tc_ir::{After, Cond, ForEach, Id, Map, OpDef, OpRef, Public, Scalar, Subject, TCRef, While};
use tc_value::Value;

use super::{state::items, NativeRoutes, OpExecutor, State};

enum Target<'a, Txn: OpExecutor> {
    Link(Link),
    Borrowed(&'a State<Txn>, pathlink::PathBuf),
}

impl<'a, Txn: OpExecutor> Target<'a, Txn> {
    fn new(
        subject: Subject,
        values: &'a HashMap<Id, State<Txn>>,
        receiver: Option<&'a State<Txn>>,
    ) -> TCResult<Self> {
        Ok(match subject {
            Subject::Link(link) => Self::Link(link),
            Subject::Ref(id, suffix) => {
                Self::Borrowed(lookup(id.as_str(), values, receiver)?, suffix)
            }
        })
    }
}

fn lookup<'a, Txn: OpExecutor>(
    id: &str,
    values: &'a HashMap<Id, State<Txn>>,
    receiver: Option<&'a State<Txn>>,
) -> TCResult<&'a State<Txn>> {
    if id == "self" {
        receiver.ok_or_else(|| TCError::bad_request("OpDef has $self but no scope"))
    } else {
        values
            .get(id)
            .ok_or_else(|| TCError::not_found(format!("unknown id ${id}")))
    }
}

macro_rules! dispatch {
    ($target:expr, $txn:expr, $method:ident, $($arg:expr),+) => {
        match $target {
            Target::Link(link) if is_state_link(&link) => {
                NativeRoutes::<Txn>::default().$method($txn, &link.path()[1..], $($arg),+).await
            }
            Target::Link(link) => $txn.$method(link, $($arg),+).await,
            Target::Borrowed(state, suffix) => state.$method($txn, suffix.as_ref(), $($arg),+).await,
        }
    };
}

enum Frame<'a, Txn: OpExecutor> {
    Tuple(std::vec::IntoIter<Scalar>, Vec<State<Txn>>),
    Map(
        std::collections::btree_map::IntoIter<Id, Scalar>,
        Id,
        Map<State<Txn>>,
    ),
    Get {
        target: Target<'a, Txn>,
        computed: bool,
    },
    Delete(Target<'a, Txn>),
    PutKey(Target<'a, Txn>, Scalar),
    PutValue(Target<'a, Txn>, Scalar),
    Post(Target<'a, Txn>),
    Cond(Scalar, Scalar),
    After(Scalar),
    WhileCond(Scalar, Scalar),
    WhileClosure(OpDef, Scalar),
    WhileState(OpDef, OpDef),
    WhileTest(OpDef, OpDef, State<Txn>),
    ForItems(Scalar, Id),
    ForOp(BoxStream<'static, TCResult<State<Txn>>>, Id),
}

// The explicit Send contract breaks trait-inference cycles through OpExecutor.
#[expect(
    clippy::manual_async_fn,
    reason = "async fn hides the required Send contract"
)]
pub fn resolve_scalar<'a, Txn>(
    scalar: Scalar,
    values: &'a HashMap<Id, State<Txn>>,
    txn: &'a Txn,
    subject: Option<&'a Arc<State<Txn>>>,
) -> impl Future<Output = TCResult<State<Txn>>> + Send + 'a
where
    Txn: OpExecutor,
{
    async move {
        let mut frames = Vec::new();
        let mut current = scalar;
        let receiver = subject.map(Arc::as_ref);
        // Only descent grows the stack. Replacing a popped frame always fits.
        loop {
            let mut push = |frame| -> TCResult<()> {
                frames.try_reserve(1).map_err(|err| {
                    TCError::internal(format!("cannot reserve resolution frame: {err}"))
                })?;

                frames.push(frame);
                Ok(())
            };

            let mut value = match current {
                Scalar::Value(value) => State::from(value),
                Scalar::Op(op) => State::Scalar(Scalar::Op(capture_op(op, values)?)),
                Scalar::Tuple(items) => {
                    let mut remaining = items.into_iter();
                    if let Some(next) = remaining.next() {
                        push(Frame::Tuple(remaining, Vec::new()))?;
                        current = next;
                        continue;
                    }

                    State::Tuple(Vec::new())
                }
                Scalar::Map(items) => {
                    let mut remaining = items.into_iter();
                    if let Some((key, next)) = remaining.next() {
                        push(Frame::Map(remaining, key, Map::new()))?;
                        current = next;
                        continue;
                    }

                    State::Map(Map::new())
                }
                Scalar::Ref(reference) => match *reference {
                    TCRef::Id(id) => lookup(id.as_str(), values, receiver)?.clone(),
                    TCRef::Op(op) => {
                        match op {
                            OpRef::Get((subject, key)) => {
                                push(Frame::Get {
                                    target: Target::new(subject, values, receiver)?,
                                    computed: matches!(key, Scalar::Ref(_)),
                                })?;

                                current = key;
                            }
                            OpRef::Delete((subject, key)) => {
                                push(Frame::Delete(Target::new(subject, values, receiver)?))?;

                                current = key;
                            }
                            OpRef::Put((subject, key, value)) => {
                                push(Frame::PutKey(
                                    Target::new(subject, values, receiver)?,
                                    value,
                                ))?;

                                current = key;
                            }
                            OpRef::Post((subject, params)) => {
                                push(Frame::Post(Target::new(subject, values, receiver)?))?;
                                current = Scalar::Map(params);
                            }
                        }

                        continue;
                    }
                    TCRef::Cond(cond) => {
                        let Cond {
                            cond,
                            then,
                            or_else,
                        } = *cond;

                        push(Frame::Cond(then, or_else))?;
                        current = Scalar::from(cond);
                        continue;
                    }
                    TCRef::After(after) => {
                        let After { when, then } = *after;
                        // A resolved dependency has already run. Check its binding
                        // without copying a potentially large discarded result.
                        if let Scalar::Ref(reference) = &when {
                            if let TCRef::Id(id) = reference.as_ref() {
                                lookup(id.as_str(), values, receiver)?;
                                current = then;
                                continue;
                            }
                        }

                        push(Frame::After(then))?;
                        current = when;
                        continue;
                    }
                    TCRef::While(while_ref) => {
                        let While {
                            cond,
                            closure,
                            state,
                        } = *while_ref;

                        push(Frame::WhileCond(closure, state))?;
                        current = cond;
                        continue;
                    }
                    TCRef::ForEach(for_each) => {
                        let ForEach {
                            items,
                            op,
                            item_name,
                        } = *for_each;

                        push(Frame::ForItems(op, item_name))?;
                        current = items;
                        continue;
                    }
                },
            };

            loop {
                let Some(frame) = frames.pop() else {
                    return Ok(value);
                };

                match frame {
                    Frame::Tuple(mut remaining, mut out) => {
                        out.push(value);
                        if let Some(next) = remaining.next() {
                            frames.push(Frame::Tuple(remaining, out));
                            current = next;
                            break;
                        }

                        value = State::Tuple(out);
                    }
                    Frame::Map(mut remaining, key, mut out) => {
                        out.insert(key, value);
                        if let Some((key, next)) = remaining.next() {
                            frames.push(Frame::Map(remaining, key, out));
                            current = next;
                            break;
                        }

                        value = State::Map(out);
                    }
                    Frame::Get { target, computed } => {
                        let key = Scalar::try_cast_from(value, |_| {
                            TCError::bad_request("expected scalar GET key")
                        })?;

                        // A literal null denotes an unkeyed read. A failed index
                        // expression must never turn into a whole-container read.
                        if computed && matches!(key, Scalar::Value(Value::None)) {
                            if let Target::Borrowed(state, suffix) = &target {
                                super::route::check_null_index(state, suffix.as_ref())?;
                            }
                        }

                        value = dispatch!(target, txn, get, key)?;
                    }
                    Frame::Delete(target) => {
                        let key = Scalar::try_cast_from(value, |_| {
                            TCError::bad_request("expected scalar DELETE key")
                        })?;

                        txn.check_write()?;
                        dispatch!(target, txn, delete, key)?;
                        value = State::default();
                    }
                    Frame::PutKey(target, next) => {
                        let key = Scalar::try_cast_from(value, |_| {
                            TCError::bad_request("expected scalar PUT key")
                        })?;

                        frames.push(Frame::PutValue(target, key));
                        current = next;
                        break;
                    }
                    Frame::PutValue(target, key) => {
                        txn.check_write()?;
                        dispatch!(target, txn, put, key, value)?;

                        value = State::default();
                    }
                    Frame::Post(target) => {
                        let State::Map(params) = value else {
                            unreachable!("resolved POST parameter map")
                        };

                        value = dispatch!(target, txn, post, params)?;
                    }
                    Frame::After(next) => {
                        drop(value);
                        current = next;
                        break;
                    }
                    Frame::Cond(then, or_else) => {
                        let boolean = condition(value)?;

                        let next = if boolean { then } else { or_else };
                        match next {
                            Scalar::Op(op) => {
                                let params = values_to_params_for_opdef(values, &op);
                                value = txn
                                    .execute_op(op, State::Map(params), subject.cloned())
                                    .await?;
                            }
                            kind => {
                                current = kind;
                                break;
                            }
                        }
                    }
                    Frame::WhileCond(closure, state) => {
                        let cond = state_to_opdef(value)?;
                        frames.push(Frame::WhileClosure(cond, state));
                        current = closure;
                        break;
                    }
                    Frame::WhileClosure(cond, state) => {
                        let closure = state_to_opdef(value)?;
                        frames.push(Frame::WhileState(cond, closure));
                        current = state;
                        break;
                    }
                    Frame::WhileState(cond, closure) => {
                        let result = txn
                            .execute_op(
                                cond.clone(),
                                State::Map(while_params(value.clone())?),
                                subject.cloned(),
                            )
                            .await?;

                        frames.push(Frame::WhileTest(cond, closure, value));
                        value = result;
                    }
                    Frame::WhileTest(cond, closure, state) => match condition(value)? {
                        false => value = state,
                        true => {
                            value = txn
                                .execute_op(
                                    closure.clone(),
                                    State::Map(while_params(state)?),
                                    subject.cloned(),
                                )
                                .await?;

                            frames.push(Frame::WhileState(cond, closure));
                        }
                    },
                    Frame::ForItems(op, name) => {
                        let items = match value {
                            State::Collection(source) => source
                                .into_items(txn.clone())
                                .await?
                                .map_ok(State::from)
                                .boxed(),
                            other => {
                                stream::iter(items(Cow::Owned(other), "for_each")?.map(Ok)).boxed()
                            }
                        };

                        frames.push(Frame::ForOp(items, name));
                        current = op;
                        break;
                    }
                    Frame::ForOp(mut items, name) => {
                        let op = state_to_opdef(value)?;
                        value = State::default();
                        while let Some(item) = items.try_next().await? {
                            let mut params = Map::new();
                            params.insert(name.clone(), item);
                            value = txn
                                .execute_op(op.clone(), State::Map(params), subject.cloned())
                                .await?;
                        }
                    }
                }
            }
        }
    }
}

fn condition<Txn: tc_collection::StorageContext>(state: State<Txn>) -> TCResult<bool> {
    match state {
        State::Scalar(Scalar::Value(Value::Number(number))) => Ok(number.cast_into()),
        _ => Err(TCError::bad_request("expected a scalar boolean condition")),
    }
}

fn capture_op<Txn: OpExecutor>(op: OpDef, values: &HashMap<Id, State<Txn>>) -> TCResult<OpDef> {
    op.capture(|id| {
        values
            .get(id)
            .cloned()
            .map(|value| {
                Scalar::try_cast_from(value, |_| {
                    TCError::bad_request(format!("OpDef capture ${id} must be a scalar value"))
                })
            })
            .transpose()
    })
}

pub fn resolve_ref<Txn>(
    reference: TCRef,
    txn: &Txn,
    subject: Option<State<Txn>>,
) -> impl Future<Output = TCResult<State<Txn>>> + Send + 'static
where
    Txn: OpExecutor,
{
    // Clone eagerly so the returned future owns its transaction before polling.
    let txn = txn.clone();
    async move {
        let subject = subject.map(Arc::new);
        resolve_scalar(
            Scalar::Ref(Box::new(reference)),
            &HashMap::new(),
            &txn,
            subject.as_ref(),
        )
        .await
    }
}

fn is_state_link(link: &Link) -> bool {
    link.host().is_none()
        && link
            .path()
            .first()
            .is_some_and(|segment| segment.as_str() == "state")
}

fn while_params<Txn: tc_collection::StorageContext>(
    state: State<Txn>,
) -> TCResult<Map<State<Txn>>> {
    let mut params = Map::new();
    let state_id: Id = "state"
        .parse()
        .map_err(|err| TCError::internal(format!("invalid while state id: {err}")))?;

    params.insert(state_id, state);
    Ok(params)
}

fn values_to_params_for_opdef<Txn: OpExecutor>(
    values: &HashMap<Id, State<Txn>>,
    opdef: &OpDef,
) -> Map<State<Txn>> {
    let mut params = Map::new();
    let mut required = std::collections::BTreeSet::new();
    opdef.requires(&mut required);
    for id in required {
        if let Some(value) = values.get(&id) {
            params.insert(id, value.clone());
        }
    }

    params
}

fn state_to_opdef<Txn: tc_collection::StorageContext>(state: State<Txn>) -> TCResult<OpDef> {
    match state {
        State::Scalar(Scalar::Op(op)) => Ok(op),
        _ => Err(TCError::bad_request("expected a callback OpDef")),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/resolve.rs"]
mod tests;
