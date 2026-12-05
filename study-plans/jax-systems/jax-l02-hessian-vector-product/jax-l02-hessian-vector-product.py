import jax
import jax.numpy as jnp

def hessian_vector_product(w: jax.Array, v: jax.Array, x: jax.Array, y: jax.Array, alpha: float) -> jax.Array:
    """
    Returns the float32 Hessian-vector product of shape (D,).
    """
    def loss(w):
        return jnp.mean(jax.nn.softplus(x @ w) - y * (x @ w)) + alpha/4 * jnp.sum(w**4)

    return jax.jvp(jax.grad(loss), (w,), (v,))[1]