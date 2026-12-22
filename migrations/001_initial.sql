CREATE TABLE state (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    fixture TEXT NOT NULL,
    now INTEGER NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE items (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL CHECK(kind IN ('hypothesis', 'intention')),
    status TEXT NOT NULL CHECK(status IN ('open', 'waiting', 'completed')),
    version INTEGER NOT NULL DEFAULT 1,
    subject INTEGER REFERENCES items(id),
    due INTEGER
);
CREATE INDEX due_items ON items(status, kind, due);
CREATE TABLE events (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    at INTEGER NOT NULL,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    body TEXT NOT NULL,
    feature TEXT,
    intention INTEGER REFERENCES items(id),
    handled INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX pending_events ON events(handled, at, id);
CREATE INDEX observations ON events(kind, feature, at, id);
CREATE TABLE revisions (
    item INTEGER NOT NULL REFERENCES items(id),
    version INTEGER NOT NULL,
    at INTEGER NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY(item, version)
);
CREATE TABLE evidence (
    item INTEGER NOT NULL,
    version INTEGER NOT NULL,
    event INTEGER NOT NULL REFERENCES events(id),
    PRIMARY KEY(item, version, event),
    FOREIGN KEY(item, version) REFERENCES revisions(item, version)
);
CREATE TABLE cycles (
    id INTEGER PRIMARY KEY,
    at INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    trigger INTEGER NOT NULL UNIQUE REFERENCES events(id),
    inputs TEXT NOT NULL
);
CREATE TABLE outbox (
    id INTEGER PRIMARY KEY,
    cycle INTEGER NOT NULL UNIQUE REFERENCES cycles(id),
    kind TEXT NOT NULL CHECK(kind IN ('inspect_camera', 'speak')),
    args TEXT NOT NULL,
    intention INTEGER REFERENCES items(id),
    requested INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    result INTEGER UNIQUE REFERENCES events(id)
);
CREATE INDEX pending_actions ON outbox(status, requested);
PRAGMA user_version = 1;
