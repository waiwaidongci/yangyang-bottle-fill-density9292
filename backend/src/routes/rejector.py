from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query

from src.enums import Role
from src.principal import current_user, require
from src.schemas.rejector import (
    MachineItem, MachineRegister, PlanPreview, RejectorStatus, SwitchDetail, SwitchInput, SwitchItem,
)
from src.services import rejector


router = APIRouter(tags=["Rejector machine"])


@router.post("/rejectors", response_model=MachineItem, status_code=201)
def register_machine(data: MachineRegister, user=Depends(require(Role.REVIEWER))):
    return rejector.register(data)


@router.get("/rejectors", response_model=list[MachineItem])
def list_machines(
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    return rejector.list_machines(limit, offset)


# Declared before "/rejectors/{machine_id}" so "switches" is not taken as an id.
@router.get("/rejectors/switches", response_model=list[SwitchItem])
def list_switches(
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    return rejector.list_switches(limit, offset)


@router.get("/rejectors/switches/{switch_id}", response_model=SwitchDetail)
def switch_detail(switch_id: UUID, _user=Depends(current_user)):
    return rejector.detail(switch_id)


@router.post("/rejectors/switches/{switch_id}/resume", response_model=SwitchDetail)
def resume_switch(switch_id: UUID, user=Depends(require(Role.REVIEWER))):
    return rejector.resume(switch_id, user["id"])


@router.get("/rejectors/{machine_id}", response_model=RejectorStatus)
def machine_status(machine_id: UUID, _user=Depends(current_user)):
    return rejector.status(machine_id)


@router.get("/runs/{run_id}/rejector/plan", response_model=PlanPreview)
def plan(
    run_id: UUID,
    machine_id: Annotated[UUID, Query()],
    _user=Depends(current_user),
):
    return rejector.preview(run_id, machine_id)


@router.post("/runs/{run_id}/rejector/switch", response_model=SwitchDetail)
def start_switch(
    run_id: UUID,
    data: SwitchInput,
    key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=96)],
    user=Depends(require(Role.REVIEWER)),
):
    return rejector.start(run_id, data.machine_id, user["id"], key)
