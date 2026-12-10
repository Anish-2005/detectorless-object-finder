"""Find every instance of a new product from one example box. No detector, no training."""

from .config import Config
from .product import Product, enrol

__all__ = ["Config", "Product", "enrol"]
