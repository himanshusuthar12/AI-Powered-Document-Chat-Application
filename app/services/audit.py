from sqlalchemy.orm import Session

from app.models import AuditLog


def record_audit(db: Session, actor_id: int | None, action: str, entity_type: str, entity_id: int | str | None, client_ip: str | None) -> None:
    db.add(AuditLog(
        actor_id=actor_id,
        action=action,
        entity_type=entity_type,
        entity_id=str(entity_id) if entity_id is not None else None,
        client_ip=client_ip,
    ))
