-- Rejector machine state, the receipt journal it acknowledges, and table switches.
CREATE TABLE rejector_machines (
    id uuid PRIMARY KEY,
    name text NOT NULL UNIQUE,
    slots integer NOT NULL CHECK (slots BETWEEN 1 AND 256),
    table jsonb NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(table) = 'array' AND jsonb_array_length(table) <= 256),
    revision bigint NOT NULL DEFAULT 0 CHECK (revision >= 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE rejector_switches (
    id uuid PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES runs(id),
    machine_id uuid NOT NULL REFERENCES rejector_machines(id),
    created_by uuid NOT NULL REFERENCES users(id),
    request_key text NOT NULL,
    baseline jsonb NOT NULL CHECK (jsonb_typeof(baseline) = 'array'),
    target jsonb NOT NULL CHECK (jsonb_typeof(target) = 'array'),
    steps jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(steps) = 'array'),
    next_step integer NOT NULL DEFAULT 0 CHECK (next_step >= 0),
    state text NOT NULL DEFAULT 'planned'
        CHECK (state IN ('planned','running','succeeded','failed')),
    failure text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    UNIQUE (created_by, request_key),
    CHECK ((state IN ('succeeded','failed')) = (finished_at IS NOT NULL)),
    -- An interrupted switch keeps a failure note while staying resumable, so a
    -- note is allowed everywhere except a clean success.
    CHECK (state <> 'succeeded' OR failure IS NULL)
);

-- One unfinished switch per run; a retry resumes it instead of planning anew.
CREATE UNIQUE INDEX rejector_switches_active ON rejector_switches (run_id)
    WHERE state IN ('planned','running');

-- The machine's durable memory: every add/remove it accepted, once per key.
CREATE TABLE rejector_receipts (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    machine_id uuid NOT NULL REFERENCES rejector_machines(id),
    switch_id uuid REFERENCES rejector_switches(id),
    op_key text NOT NULL,
    action text NOT NULL CHECK (action IN ('add','remove')),
    rectangle jsonb NOT NULL
        CHECK (jsonb_typeof(rectangle) = 'array' AND jsonb_array_length(rectangle) = 4),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (machine_id, op_key)
);

CREATE INDEX rejector_receipts_switch ON rejector_receipts (switch_id, id);
CREATE INDEX rejector_switches_recent ON rejector_switches (created_at DESC, id DESC);
