#![forbid(unsafe_code)]

mod class;
mod codec;
mod gateway;
mod resolve;
mod route;
mod state;
mod view;

pub use tc_collection::{
    tensor::{AxisRange, Range, Tensor, TensorReduceResult},
    Collection,
};
pub use tc_value::class::{Class, NativeClass};

pub use self::{
    class::{validate_classes, ClassDef, ClassError, ClassInstance, Object, MAX_INHERITANCE_DEPTH},
    codec::{
        decode_state, finish_state_tag, read_state, BTreeType, CollectionType, ObjectType,
        StateDecoder, StateType, TableType, TensorType,
    },
    gateway::{Gateway, OpExecutor},
    resolve::{resolve_ref, resolve_scalar as resolve},
    route::{route_scalar, NativeRoutes},
    state::State,
    view::{ObjectView, StateNode, StateView},
};
