"""climfuse — harmonise and merge multiple climate datasets."""
from .regrid import regrid_bilinear, block_average
from .bias import quantile_mapping, quantile_delta_mapping
from .merge import triple_collocation, inverse_variance_merge, ml_merge
from .qc import range_check, spike_check, snht
from .synthetic import make_products

__all__ = ["regrid_bilinear", "block_average", "quantile_mapping", "quantile_delta_mapping",
           "triple_collocation", "inverse_variance_merge", "ml_merge", "range_check", "spike_check",
           "snht", "make_products"]
__version__ = "0.1.0"
