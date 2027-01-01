from mlp_api.storage.object_store import ObjectStore
from mlp_core import config


def set_expiry_rules() -> None:
    """`set-expiry-rules`: install.sh's call, once the object store has its buckets."""
    object_store = ObjectStore()
    object_store.set_expiry(config.KUBEFLOW_BUCKET, config.KUBEFLOW_EXPIRY_DAYS)
    object_store.set_expiry(object_store.bucket, config.PLATFORM_EXPIRY_DAYS)
