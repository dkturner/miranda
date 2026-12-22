CREATE TABLE notebook_state (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    catalogue_cursor INTEGER NOT NULL DEFAULT 0,
    pages TEXT NOT NULL DEFAULT '{}',
    fetched_at INTEGER NOT NULL DEFAULT 0,
    reflection TEXT NOT NULL DEFAULT ''
);
INSERT INTO notebook_state(singleton) VALUES(1);
CREATE TABLE memory_links (
    input INTEGER NOT NULL REFERENCES events(id),
    stage TEXT NOT NULL CHECK(stage IN ('reading_note','long_term_memory')),
    output INTEGER NOT NULL REFERENCES events(id),
    PRIMARY KEY(input,stage)
);
CREATE INDEX memory_sources ON memory_links(output);
PRAGMA user_version=2;
