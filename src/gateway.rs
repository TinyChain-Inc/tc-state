//! Transaction-bound access to host resources.

use std::future::Future;
use std::sync::Arc;

use pathlink::Link;
use tc_ir::{Map, Scalar};

use super::{ClassDef, State};

/// Trusted host capability for resource access and Class lookup.
///
/// Calls retain the transaction's authority and execution scope. Resource owners
/// enforce their permissions; implementing this trait does not grant access.
pub trait Gateway: tc_collection::StorageContext + Sized + 'static {
    /// Reject effects forbidden by the inherited execution scope before mutation.
    /// This is an execution-scope check, not complete resource authorization.
    /// Pure POST calculations and fresh literal construction remain available.
    fn check_write(&self) -> tc_error::TCResult<()>;

    /// Return the installed definition and its scope in the same transaction.
    fn resolve_class(
        &self,
        identity: &Link,
    ) -> impl Future<Output = tc_error::TCResult<(Arc<ClassDef>, Self)>> + Send;

    fn get(
        &self,
        target: Link,
        key: Scalar,
    ) -> impl Future<Output = tc_error::TCResult<State<Self>>> + Send;

    fn put(
        &self,
        target: Link,
        key: Scalar,
        value: State<Self>,
    ) -> impl Future<Output = tc_error::TCResult<()>> + Send;

    fn post(
        &self,
        target: Link,
        params: Map<State<Self>>,
    ) -> impl Future<Output = tc_error::TCResult<State<Self>>> + Send;

    fn delete(
        &self,
        target: Link,
        key: Scalar,
    ) -> impl Future<Output = tc_error::TCResult<()>> + Send;
}

/// Trusted host capability for executing a bound operation definition.
///
/// The host owns scheduling, admission, deadlines, and cancellation.
/// This capability does not independently grant permissions.
pub trait OpExecutor: Gateway {
    fn execute_op(
        &self,
        definition: tc_ir::OpDef,
        args: State<Self>,
        subject: Option<Arc<State<Self>>>,
    ) -> impl Future<Output = tc_error::TCResult<State<Self>>> + Send;
}
