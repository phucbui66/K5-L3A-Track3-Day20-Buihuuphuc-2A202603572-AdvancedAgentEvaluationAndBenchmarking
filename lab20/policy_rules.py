"""Executable version of benchmarks/tau2_bench_lite/policy.md (rules R1-R4).

Used twice:
  * Block 1 — to detect an INVALID golden answer (a checker bug),
  * Block 3 — to detect agent policy violations in failed runs.

The tools of the environment do NOT enforce R1-reason / R3-refund rules; you must.
"""
from __future__ import annotations

ALLOWED_CANCEL_REASONS = {"no longer needed", "ordered by mistake"}


def check_action(db: dict, name: str, arguments: dict) -> list[str]:
    """Return the sorted list of violated rule ids for ONE write action, evaluated on ``db`` = the state
    *before* the action. Return [] for read/terminal tools or compliant actions.

    Rule ids:
      "R0"  the order does not exist in ``db`` (no other rule is checked then)
      "R1"  cancel_pending_order: order not 'pending' OR reason not exactly one of ALLOWED_CANCEL_REASONS
      "R2"  modify_pending_order_address: order not 'pending'
      "R3"  return_delivered_order_items: order not 'delivered' OR payment_method_id is neither the order's
            ORIGINAL payment method (payment_history[0]; an order with an empty payment_history has no original
            method) nor a gift card ('gift_card_' prefix) that belongs to the order's user
      "R4"  exchange_delivered_order_items: order not 'delivered' OR any new item is not an available variant
            of the SAME product as the old item at the same position, or equals the old item, OR item_ids and
            new_item_ids are empty or of different lengths (positions must pair up one-to-one)
    Each rule id appears at most once.
    """
    if name not in {"cancel_pending_order", "modify_pending_order_address",
                    "return_delivered_order_items", "exchange_delivered_order_items"}:
        return []

    order = db.get("orders", {}).get(arguments.get("order_id"))
    if order is None:
        return ["R0"]

    if name == "cancel_pending_order":
        return ["R1"] if (order.get("status") != "pending"
                          or arguments.get("reason") not in ALLOWED_CANCEL_REASONS) else []
    if name == "modify_pending_order_address":
        return ["R2"] if order.get("status") != "pending" else []
    if name == "return_delivered_order_items":
        if order.get("status") != "delivered":
            return ["R3"]
        history = order.get("payment_history") or []
        original = history[0].get("payment_method_id") if history else None
        method = arguments.get("payment_method_id")
        user = db.get("users", {}).get(order.get("user_id"), {})
        methods = user.get("payment_methods", {})
        is_original = original is not None and method == original
        is_owned_gift_card = (isinstance(method, str) and method.startswith("gift_card_")
                              and method in methods)
        return [] if is_original or is_owned_gift_card else ["R3"]

    if order.get("status") != "delivered":
        return ["R4"]
    item_ids, new_item_ids = arguments.get("item_ids"), arguments.get("new_item_ids")
    if (not isinstance(item_ids, list) or not item_ids or not isinstance(new_item_ids, list)
            or not new_item_ids or len(item_ids) != len(new_item_ids)):
        return ["R4"]
    items = {item.get("item_id"): item for item in order.get("items", [])}
    for old_id, new_id in zip(item_ids, new_item_ids):
        old_item = items.get(old_id)
        if old_item is None or old_id == new_id:
            return ["R4"]
        product = db.get("products", {}).get(old_item.get("product_id"), {})
        variant = product.get("variants", {}).get(new_id)
        if variant is None or not variant.get("available"):
            return ["R4"]
    return []
