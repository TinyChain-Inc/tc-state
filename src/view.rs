use std::{collections::btree_map, vec};

use tc_collection::{collection::CollectionSchema, CollectionType, StorageContext};
use tc_error::{TCError, TCResult};
use tc_ir::{Id, IntoView, Map, Scalar};

use crate::{ClassDef, Object, State};

/// A transaction-consistent terminal representation of a user-defined object.
pub enum ObjectView {
    Class(ClassDef),
    Instance {
        parent: Box<StateView>,
        class: ClassDef,
        members: Map<StateView>,
    },
}

/// A transaction-consistent terminal representation of [`State`].
/// Collection streams retain their own native resources until consumption or drop.
pub enum StateView {
    Scalar(Scalar),
    Map(Map<StateView>),
    Tuple(Vec<StateView>),
    Collection(tc_collection::CollectionView),
    Object(Box<ObjectView>),
}

/// Borrowed inspection of a State node. Traversal and retention consume the
/// node. The caller supplies retention and owns the resulting handle's scope.
pub struct StateNode<'a, Txn: StorageContext, R> {
    state: &'a State<Txn>,
    retain: &'a dyn Fn(&State<Txn>) -> TCResult<R>,
}

impl<'a, Txn: StorageContext, R> StateNode<'a, Txn, R> {
    pub fn new(state: &'a State<Txn>, retain: &'a dyn Fn(&State<Txn>) -> TCResult<R>) -> Self {
        Self { state, retain }
    }

    pub fn into_entries(self) -> Result<impl Iterator<Item = (&'a Id, Self)>, Self> {
        let State::Map(map) = self.state else {
            return Err(self);
        };

        Ok(map
            .iter()
            .map(move |(key, state)| (key, Self { state, ..self })))
    }

    pub fn into_elements(self) -> Result<impl Iterator<Item = Self>, Self> {
        let State::Tuple(tuple) = self.state else {
            return Err(self);
        };

        Ok(tuple.iter().map(move |state| Self { state, ..self }))
    }

    pub fn scalar(&self) -> Option<&'a Scalar> {
        match self.state {
            State::Scalar(scalar) => Some(scalar),
            _ => None,
        }
    }

    pub fn class(&self) -> Option<&'a ClassDef> {
        match self.state {
            State::Object(object) => match object.as_ref() {
                Object::Class(class) => Some(class),
                Object::Instance(_) => None,
            },
            _ => None,
        }
    }

    pub fn collection_class(&self) -> Option<CollectionType> {
        match self.state {
            State::Collection(collection) => Some(collection.class()),
            State::Chain(chain) => Some(chain.class()),
            _ => None,
        }
    }

    pub fn collection_schema(&self) -> TCResult<Option<CollectionSchema>> {
        match self.state {
            State::Collection(collection) => collection.schema().map(Some),
            State::Chain(chain) => chain.schema().map(Some),
            _ => Ok(None),
        }
    }

    pub fn retain(self) -> TCResult<R> {
        (self.retain)(self.state)
    }
}

enum Frame<Txn: StorageContext> {
    Tuple {
        remaining: vec::IntoIter<State<Txn>>,
        values: Vec<StateView>,
    },
    Map {
        remaining: btree_map::IntoIter<Id, State<Txn>>,
        key: Id,
        values: Map<StateView>,
    },
    InstanceParent {
        class: Box<ClassDef>,
        members: Map<State<Txn>>,
    },
    InstanceMembers {
        parent: Box<StateView>,
        class: Box<ClassDef>,
        remaining: btree_map::IntoIter<Id, State<Txn>>,
        key: Id,
        values: Map<StateView>,
    },
}

fn push_frame<Txn: StorageContext>(
    frames: &mut Vec<Frame<Txn>>,
    frame: Frame<Txn>,
) -> TCResult<()> {
    frames
        .try_reserve(1)
        .map_err(|error| TCError::internal(format!("cannot reserve view frames: {error}")))?;

    frames.push(frame);
    Ok(())
}

async fn state_view<Txn>(state: State<Txn>, txn: &Txn) -> TCResult<StateView>
where
    Txn: StorageContext + 'static,
{
    let mut frames = Vec::new();
    let mut current = state;
    loop {
        let mut view = match current {
            State::Scalar(scalar) => StateView::Scalar(scalar),
            State::Collection(collection) => {
                StateView::Collection(collection.into_view(txn.clone()).await?)
            }
            State::Chain(chain) => StateView::Collection(chain.into_view(txn.clone()).await?),
            State::Tuple(items) => {
                let mut remaining = items.into_iter();
                if let Some(next) = remaining.next() {
                    push_frame(
                        &mut frames,
                        Frame::Tuple {
                            remaining,
                            values: Vec::new(),
                        },
                    )?;

                    current = next;
                    continue;
                }

                StateView::Tuple(Vec::new())
            }
            State::Map(items) => {
                let mut remaining = items.into_iter();
                if let Some((key, next)) = remaining.next() {
                    push_frame(
                        &mut frames,
                        Frame::Map {
                            remaining,
                            key,
                            values: Map::new(),
                        },
                    )?;

                    current = next;
                    continue;
                }

                StateView::Map(Map::new())
            }
            State::Object(object) => match *object {
                Object::Class(class) => StateView::Object(Box::new(ObjectView::Class(class))),
                Object::Instance(instance) => {
                    let (parent, class, members) = instance.into_parts();
                    push_frame(
                        &mut frames,
                        Frame::InstanceParent {
                            class: Box::new(class),
                            members,
                        },
                    )?;

                    current = parent;
                    continue;
                }
            },
        };

        loop {
            let Some(frame) = frames.pop() else {
                return Ok(view);
            };

            view = match frame {
                Frame::Tuple {
                    mut remaining,
                    mut values,
                } => {
                    values.try_reserve(1).map_err(|error| {
                        TCError::internal(format!("cannot reserve view tuple: {error}"))
                    })?;

                    values.push(view);
                    if let Some(next) = remaining.next() {
                        frames.push(Frame::Tuple { remaining, values });
                        current = next;
                        break;
                    }

                    StateView::Tuple(values)
                }
                Frame::Map {
                    mut remaining,
                    key,
                    mut values,
                } => {
                    values.insert(key, view);
                    if let Some((key, next)) = remaining.next() {
                        frames.push(Frame::Map {
                            remaining,
                            key,
                            values,
                        });

                        current = next;
                        break;
                    }

                    StateView::Map(values)
                }
                Frame::InstanceParent { class, members } => {
                    let mut remaining = members.into_iter();
                    if let Some((key, next)) = remaining.next() {
                        frames.push(Frame::InstanceMembers {
                            parent: Box::new(view),
                            class,
                            remaining,
                            key,
                            values: Map::new(),
                        });

                        current = next;
                        break;
                    }

                    StateView::Object(Box::new(ObjectView::Instance {
                        parent: Box::new(view),
                        class: *class,
                        members: Map::new(),
                    }))
                }
                Frame::InstanceMembers {
                    parent,
                    class,
                    mut remaining,
                    key,
                    mut values,
                } => {
                    values.insert(key, view);
                    if let Some((key, next)) = remaining.next() {
                        frames.push(Frame::InstanceMembers {
                            parent,
                            class,
                            remaining,
                            key,
                            values,
                        });

                        current = next;
                        break;
                    }

                    StateView::Object(Box::new(ObjectView::Instance {
                        parent,
                        class: *class,
                        members: values,
                    }))
                }
            };
        }
    }
}

impl<Txn> IntoView for State<Txn>
where
    Txn: StorageContext + 'static,
{
    type Txn = Txn;
    type View = StateView;
    async fn into_view(self, txn: Txn) -> TCResult<Self::View> {
        state_view(self, &txn)
            .await
            .map_err(|error| txn.storage_error(error))
    }
}
