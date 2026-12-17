use std::future::Future;

use destream::de::{self, Error as _, FromStream};
use futures::future::BoxFuture;
use pathlink::PathBuf;
use tc_collection::StorageContext;
use tc_ir::{Id, Map, Scalar};
use tc_value::{class::NativeClass, Value};

use crate::{
    codec::class::{ObjectType, StateType},
    ClassDef, ClassInstance, Object, State,
};

fn descend<E: de::Error>(remaining: usize) -> Result<usize, E> {
    remaining.checked_sub(1).ok_or_else(|| {
        E::custom(format!(
            "State structural nesting exceeds {}",
            tc_ir::MAX_SCALAR_DEPTH
        ))
    })
}

impl<Txn: StorageContext> de::FromStream for State<Txn> {
    type Context = Txn;

    async fn from_stream<D: de::Decoder>(context: Txn, decoder: &mut D) -> Result<Self, D::Error> {
        decode_state(context, decoder, tc_ir::MAX_SCALAR_DEPTH).await
    }
}

/// Decode State using its caller's remaining structural allowance and delegated
/// collection allocation context.
pub fn decode_state<Txn: StorageContext, D: de::Decoder>(
    context: Txn,
    decoder: &mut D,
    remaining: usize,
) -> BoxFuture<'_, Result<State<Txn>, D::Error>> {
    // Keep the decoder's recursive future out of its consumers' frames.
    Box::pin(async move {
        read_state(
            &Native(context),
            true,
            decoder,
            remaining.min(tc_ir::MAX_SCALAR_DEPTH),
        )
        .await
    })
}

/// The destination of a format-neutral State traversal. Container outputs are
/// built incrementally. The collection destination owns its enclosing tag so
/// it can finish immediately or retain a cursor for a streaming consumer.
/// Only a collection at the root can take over the stream.
pub trait StateDecoder<D: de::Decoder>: Sync {
    type Output: Send;
    type Mapping: Send;
    type Sequence: Send;
    type Error: Send;

    fn error(error: D::Error) -> Self::Error;

    fn admit(&self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn scalar(&self, value: Scalar) -> Result<Self::Output, Self::Error>;

    fn class(&self, class: ClassDef) -> Result<Self::Output, Self::Error>;

    fn sequence(&self) -> Result<Self::Sequence, Self::Error>;

    fn push(&self, sequence: &mut Self::Sequence, value: Self::Output) -> Result<(), Self::Error>;

    fn tuple(&self, sequence: Self::Sequence) -> Result<Self::Output, Self::Error>;

    fn mapping(&self) -> Result<Self::Mapping, Self::Error>;

    fn contains(&self, map: &Self::Mapping, key: &Id) -> Result<bool, Self::Error>;

    fn insert(
        &self,
        map: &mut Self::Mapping,
        key: Id,
        value: Self::Output,
    ) -> Result<(), Self::Error>;

    fn map(&self, map: Self::Mapping) -> Result<Self::Output, Self::Error>;

    fn collection(
        &self,
        root: bool,
        decoder: &mut D,
        class: tc_collection::CollectionType,
        tag: de::Container,
    ) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send;

    fn instance<'a>(
        &'a self,
        decoder: &'a mut D,
        remaining: usize,
    ) -> BoxFuture<'a, Result<Self::Output, Self::Error>>;
}

/// Read one State directly into the caller's destination.
pub async fn read_state<D: de::Decoder, V: StateDecoder<D>>(
    visitor: &V,
    root: bool,
    decoder: &mut D,
    remaining: usize,
) -> Result<V::Output, V::Error> {
    visitor.admit()?;
    match decoder.peek_kind().await.map_err(V::error)? {
        de::Kind::Leaf => {
            let value = Box::pin(Value::from_stream((), decoder))
                .await
                .map_err(V::error)?;

            visitor.scalar(Scalar::from(value))
        }
        de::Kind::Seq => tuple(visitor, decoder, remaining).await,
        de::Kind::Map => {
            let mut cursor = decoder
                .open_container(de::Kind::Map, None)
                .await
                .map_err(V::error)?;

            let first = if cursor.slot() == de::Slot::End {
                None
            } else {
                let key = String::from_stream((), decoder).await.map_err(V::error)?;
                decoder.finish_child(&mut cursor).await.map_err(V::error)?;
                match key.parse::<Id>() {
                    Ok(id) => Some(id),
                    Err(_) => {
                        return Box::pin(tagged(visitor, root, decoder, cursor, key, remaining))
                            .await
                    }
                }
            };

            visitor.map(map(visitor, decoder, cursor, first, remaining).await?)
        }
    }
}

async fn tuple<D: de::Decoder, V: StateDecoder<D>>(
    visitor: &V,
    decoder: &mut D,
    remaining: usize,
) -> Result<V::Output, V::Error> {
    let remaining = descend::<D::Error>(remaining).map_err(V::error)?;
    let mut cursor = decoder
        .open_container(de::Kind::Seq, None)
        .await
        .map_err(V::error)?;

    let mut values = visitor.sequence()?;

    while cursor.slot() != de::Slot::End {
        let value = Box::pin(read_state(visitor, false, decoder, remaining)).await?;
        decoder.finish_child(&mut cursor).await.map_err(V::error)?;
        visitor.push(&mut values, value)?;
    }

    visitor.tuple(values)
}

async fn map<D: de::Decoder, V: StateDecoder<D>>(
    visitor: &V,
    decoder: &mut D,
    mut cursor: de::Container,
    mut first: Option<Id>,
    remaining: usize,
) -> Result<V::Mapping, V::Error> {
    let remaining = descend::<D::Error>(remaining).map_err(V::error)?;
    let mut values = visitor.mapping()?;

    while cursor.slot() != de::Slot::End {
        let id = if let Some(id) = first.take() {
            id
        } else {
            let key = String::from_stream((), decoder).await.map_err(V::error)?;
            decoder.finish_child(&mut cursor).await.map_err(V::error)?;
            key.parse()
                .map_err(|error| V::error(D::Error::custom(error)))?
        };

        if visitor.contains(&values, &id)? {
            return Err(V::error(D::Error::custom("duplicate state map member")));
        }

        let value = Box::pin(read_state(visitor, false, decoder, remaining)).await?;
        decoder.finish_child(&mut cursor).await.map_err(V::error)?;
        visitor.insert(&mut values, id, value)?;
    }

    Ok(values)
}

async fn tagged<D: de::Decoder, V: StateDecoder<D>>(
    visitor: &V,
    root: bool,
    decoder: &mut D,
    mut cursor: de::Container,
    key: String,
    remaining: usize,
) -> Result<V::Output, V::Error> {
    let path = key.parse::<PathBuf>().ok();
    let class = path.as_deref().and_then(StateType::from_path);

    let state = match class {
        Some(StateType::Map) => {
            let members = decoder
                .open_container(de::Kind::Map, None)
                .await
                .map_err(V::error)?;

            visitor.map(map(visitor, decoder, members, None, remaining).await?)?
        }
        Some(StateType::Tuple) => {
            if decoder.peek_kind().await.map_err(V::error)? != de::Kind::Seq {
                return Err(V::error(D::Error::custom(
                    "expected a TinyChain state tuple",
                )));
            }

            Box::pin(tuple(visitor, decoder, remaining)).await?
        }
        Some(StateType::Collection(class)) => {
            return Box::pin(visitor.collection(root, decoder, class, cursor)).await;
        }
        Some(StateType::Scalar(_)) | None => {
            return Box::pin(tc_ir::decode_scalar_entry(
                decoder, cursor, key, path, remaining,
            ))
            .await
            .map_err(V::error)
            .and_then(|value| visitor.scalar(value));
        }
        Some(StateType::Object(ObjectType::Class)) => {
            let remaining = descend::<D::Error>(remaining).map_err(V::error)?;
            let class = Box::pin(ClassDef::decode_with_depth(decoder, remaining))
                .await
                .map_err(V::error)?;

            visitor.class(class)?
        }
        Some(StateType::Object(ObjectType::Instance)) => {
            let remaining = descend::<D::Error>(remaining).map_err(V::error)?;
            visitor.instance(decoder, remaining).await?
        }
    };

    Box::pin(finish_state_tag(decoder, &mut cursor))
        .await
        .map_err(V::error)?;

    Ok(state)
}

struct Native<Txn>(Txn);

impl<Txn: StorageContext, D: de::Decoder> StateDecoder<D> for Native<Txn> {
    type Output = State<Txn>;
    type Mapping = Map<State<Txn>>;
    type Sequence = Vec<State<Txn>>;
    type Error = D::Error;

    fn error(error: D::Error) -> Self::Error {
        error
    }

    fn scalar(&self, value: Scalar) -> Result<Self::Output, Self::Error> {
        Ok(State::from(value))
    }

    fn class(&self, class: ClassDef) -> Result<Self::Output, Self::Error> {
        Ok(State::from(Object::Class(class)))
    }

    fn sequence(&self) -> Result<Self::Sequence, Self::Error> {
        Ok(Vec::new())
    }

    fn push(&self, sequence: &mut Self::Sequence, value: Self::Output) -> Result<(), Self::Error> {
        sequence.try_reserve(1).map_err(D::Error::custom)?;
        sequence.push(value);
        Ok(())
    }

    fn tuple(&self, sequence: Self::Sequence) -> Result<Self::Output, Self::Error> {
        Ok(State::Tuple(sequence))
    }

    fn mapping(&self) -> Result<Self::Mapping, Self::Error> {
        Ok(Map::new())
    }

    fn contains(&self, map: &Self::Mapping, key: &Id) -> Result<bool, Self::Error> {
        Ok(map.contains_key(key))
    }

    fn insert(
        &self,
        map: &mut Self::Mapping,
        key: Id,
        value: Self::Output,
    ) -> Result<(), Self::Error> {
        map.insert(key, value);
        Ok(())
    }

    fn map(&self, map: Self::Mapping) -> Result<Self::Output, Self::Error> {
        Ok(State::Map(map))
    }

    async fn collection(
        &self,
        _root: bool,
        decoder: &mut D,
        class: tc_collection::CollectionType,
        mut tag: de::Container,
    ) -> Result<Self::Output, Self::Error> {
        let collection = Box::pin(tc_collection::decode_collection(
            class,
            self.0.clone(),
            decoder,
        ))
        .await?;

        finish_state_tag(decoder, &mut tag).await?;
        Ok(State::Collection(collection))
    }

    fn instance<'a>(
        &'a self,
        decoder: &'a mut D,
        remaining: usize,
    ) -> BoxFuture<'a, Result<Self::Output, Self::Error>> {
        Box::pin(instance(self, decoder, remaining))
    }
}

// Keep the delimiter future out of every enclosing instance's polling frame.
// Both this helper and its child decoder are boxed at recursive boundaries.
async fn state_field<Txn: StorageContext, D: de::Decoder>(
    native: &Native<Txn>,
    decoder: &mut D,
    sequence: &mut de::Container,
    remaining: usize,
) -> Result<State<Txn>, D::Error> {
    require_field::<D::Error>(sequence, 0)?;
    let value = Box::pin(read_state(native, false, decoder, remaining)).await?;
    decoder.finish_child(sequence).await?;
    Ok(value)
}

fn require_field<E: de::Error>(sequence: &de::Container, index: usize) -> Result<(), E> {
    if sequence.slot() == de::Slot::End {
        Err(E::invalid_length(index, 3))
    } else {
        Ok(())
    }
}

async fn class_field<D: de::Decoder>(
    decoder: &mut D,
    sequence: &mut de::Container,
    remaining: usize,
) -> Result<ClassDef, D::Error> {
    require_field::<D::Error>(sequence, 1)?;
    let class = Box::pin(ClassDef::decode_with_depth(decoder, remaining)).await?;
    decoder.finish_child(sequence).await?;
    Ok(class)
}

async fn members_field<Txn: StorageContext, D: de::Decoder>(
    native: &Native<Txn>,
    decoder: &mut D,
    sequence: &mut de::Container,
    remaining: usize,
) -> Result<Map<State<Txn>>, D::Error> {
    require_field::<D::Error>(sequence, 2)?;
    if decoder.peek_kind().await? != de::Kind::Map {
        return Err(de::Error::custom("expected a TinyChain state map"));
    }

    let cursor = decoder.open_container(de::Kind::Map, None).await?;
    let members = map(native, decoder, cursor, None, remaining).await?;

    decoder.finish_child(sequence).await?;
    if sequence.slot() != de::Slot::End {
        return Err(de::Error::invalid_length(4, 3));
    }

    Ok(members)
}

async fn instance<Txn: StorageContext, D: de::Decoder>(
    native: &Native<Txn>,
    decoder: &mut D,
    remaining: usize,
) -> Result<State<Txn>, D::Error> {
    let mut cursor = decoder.open_container(de::Kind::Seq, Some(3)).await?;
    let parent = Box::pin(state_field(native, decoder, &mut cursor, remaining)).await?;

    let class = Box::pin(class_field(decoder, &mut cursor, remaining)).await?;
    let members = Box::pin(members_field(native, decoder, &mut cursor, remaining)).await?;

    Ok(State::from(Object::Instance(ClassInstance::new(
        parent, class, members,
    ))))
}

/// Finish a tagged State after its payload has been consumed.
pub async fn finish_state_tag<D: de::Decoder>(
    decoder: &mut D,
    map: &mut de::Container,
) -> Result<(), D::Error> {
    decoder.finish_child(map).await?;
    if map.slot() != de::Slot::End {
        return Err(de::Error::custom("unexpected extra State type map entry"));
    }

    Ok(())
}
