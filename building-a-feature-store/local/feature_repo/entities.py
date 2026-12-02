"""Entities: the business objects features describe (docs/03-data-model.md §2)."""

from feast import Entity, ValueType

customer = Entity(
    name="customer",
    join_keys=["customer_id"],
    value_type=ValueType.INT64,
    description="A card holder. customer_id is present in every authorization request.",
    owner="fraud-ds@example.com",
    tags={"domain": "payments"},
)

merchant = Entity(
    name="merchant",
    join_keys=["merchant_id"],
    value_type=ValueType.INT64,
    description="The merchant receiving the payment.",
    owner="fraud-ds@example.com",
    tags={"domain": "payments"},
)
