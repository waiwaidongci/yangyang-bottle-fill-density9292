"""Persistent rejector machines, switch records, and their receipt journal."""
from uuid import uuid4

from psycopg.types.json import Jsonb

from src.domain.rejector import table as normalize_table


MACHINE = "id, name, slots, table, revision, updated_at"
SWITCH = ("id, run_id, machine_id, state, baseline, target, steps, next_step, "
          "failure, created_at, updated_at, finished_at")


def register_machine(conn, name, slots, rectangles):
    rectangles = normalize_table(rectangles)
    item = conn.execute(
        f"""INSERT INTO rejector_machines(id,name,slots,table)
        VALUES (%s,%s,%s,%s) ON CONFLICT(name) DO NOTHING RETURNING {MACHINE}""",
        (uuid4(), name, slots, Jsonb([list(rect) for rect in rectangles])),
    ).fetchone()
    if item:
        seed_receipts(conn, item["id"], rectangles)
        return item, True
    return conn.execute(f"SELECT {MACHINE} FROM rejector_machines WHERE name=%s", (name,)).fetchone(), False


def seed_receipts(conn, machine_id, rectangles):
    """Record the machine's initial table as install receipts.

    Without these, replaying the journal after a restart would try to remove a
    rectangle it never saw added.  Each installed rectangle gets a stable key so
    seeding is idempotent.
    """
    for rect in normalize_table(rectangles):
        conn.execute(
            """INSERT INTO rejector_receipts(machine_id,switch_id,op_key,action,rectangle)
            VALUES (%s,NULL,%s,'add',%s) ON CONFLICT(machine_id,op_key) DO NOTHING""",
            (machine_id, f"install:{':'.join(repr(value) for value in rect)}", Jsonb(list(rect))),
        )


def machine(conn, machine_id, lock=False):
    statement = "SELECT * FROM rejector_machines WHERE id=%s" + (" FOR UPDATE" if lock else "")
    return conn.execute(statement, (machine_id,)).fetchone()


def machine_by_name(conn, name):
    return conn.execute(f"SELECT {MACHINE} FROM rejector_machines WHERE name=%s", (name,)).fetchone()


def machines_recent(conn, limit, offset):
    return conn.execute(
        f"SELECT {MACHINE} FROM rejector_machines ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
        (limit, offset),
    ).fetchall()


def set_machine_table(conn, machine_id, rectangles):
    return conn.execute(
        f"""UPDATE rejector_machines SET table=%s, revision=revision+1, updated_at=now()
        WHERE id=%s RETURNING {MACHINE}""",
        (Jsonb([list(rect) for rect in normalize_table(rectangles)]), machine_id),
    ).fetchone()


def create_switch(conn, run_id, machine_id, actor_id, key, baseline, target, steps):
    created = conn.execute(
        f"""INSERT INTO rejector_switches(id,run_id,machine_id,created_by,request_key,baseline,target,steps)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT(created_by,request_key) DO NOTHING RETURNING {SWITCH}""",
        (uuid4(), run_id, machine_id, actor_id, key,
         Jsonb([list(rect) for rect in baseline]), Jsonb([list(rect) for rect in target]),
         Jsonb([{"action": action, "rectangle": list(rect)} for action, rect in steps])),
    ).fetchone()
    if created:
        return created, True
    return switch_by_key(conn, actor_id, key), False


def switch_by_key(conn, actor_id, key):
    return conn.execute(
        f"SELECT {SWITCH} FROM rejector_switches WHERE created_by=%s AND request_key=%s",
        (actor_id, key),
    ).fetchone()


def active_switch(conn, run_id, lock=False):
    statement = f"SELECT {SWITCH} FROM rejector_switches WHERE run_id=%s AND state IN ('planned','running')"
    if lock:
        statement += " FOR UPDATE"
    return conn.execute(statement, (run_id,)).fetchone()


def switch(conn, switch_id, lock=False):
    statement = "SELECT * FROM rejector_switches WHERE id=%s" + (" FOR UPDATE" if lock else "")
    return conn.execute(statement, (switch_id,)).fetchone()


def update_switch(conn, switch_id, state, failure=None, next_step=None):
    """Move a switch to a new state.  ``next_step`` is preserved unless given."""
    step_clause = "next_step=%s," if next_step is not None else ""
    params = ([next_step] if next_step is not None else []) + [state, failure, state, switch_id]
    return conn.execute(
        f"""UPDATE rejector_switches SET {step_clause} state=%s, failure=%s, updated_at=now(),
        finished_at=CASE WHEN %s IN ('succeeded','failed') THEN now() ELSE NULL END
        WHERE id=%s RETURNING {SWITCH}""",
        tuple(params),
    ).fetchone()


def switches_recent(conn, limit, offset):
    return conn.execute(
        f"SELECT {SWITCH} FROM rejector_switches ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
        (limit, offset),
    ).fetchall()


# -- receipt journal --------------------------------------------------------

def record_receipt(conn, machine_id, switch_id, op_key, action, rect):
    row = conn.execute(
        """INSERT INTO rejector_receipts(machine_id,switch_id,op_key,action,rectangle)
        VALUES (%s,%s,%s,%s,%s) ON CONFLICT(machine_id,op_key) DO NOTHING RETURNING id""",
        (machine_id, switch_id, op_key, action, Jsonb(list(rect))),
    ).fetchone()
    return row is not None


def receipts_for_machine(conn, machine_id):
    return conn.execute(
        "SELECT op_key, action, rectangle FROM rejector_receipts WHERE machine_id=%s ORDER BY id",
        (machine_id,),
    ).fetchall()


def receipts_count_for_switch(conn, switch_id):
    return conn.execute(
        "SELECT count(*) AS count FROM rejector_receipts WHERE switch_id=%s", (switch_id,),
    ).fetchone()["count"]
