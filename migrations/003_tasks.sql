CREATE TABLE tasks (
    id INTEGER PRIMARY KEY,
    source INTEGER NOT NULL UNIQUE REFERENCES events(id),
    kind TEXT NOT NULL DEFAULT 'commitment' CHECK(kind IN ('commitment','article_read','article_question')),
    goal TEXT NOT NULL,
    file TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open','completed','blocked','cancelled')),
    offset INTEGER NOT NULL DEFAULT 0 CHECK(offset >= 0),
    file_version TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX tasks_by_status ON tasks(status,id);
INSERT INTO tasks(source,kind,goal,status,notes)
SELECT p.id,'article_read','Read ' || json_extract(p.body,'$.title'),
       CASE WHEN n.id IS NULL THEN 'open' ELSE 'completed' END,coalesce(json_extract(n.body,'$.text'),'')
FROM events p LEFT JOIN memory_links l ON l.input=p.id AND l.stage='reading_note'
LEFT JOIN events n ON n.id=l.output WHERE p.kind='web_page';
INSERT INTO tasks(source,kind,goal)
SELECT n.id,'article_question',json_extract(n.body,'$.question')
FROM events n JOIN memory_links l ON l.output=n.id AND l.stage='reading_note'
JOIN events p ON p.id=l.input AND p.kind='web_page'
WHERE n.kind='reading_note' AND json_type(p.body,'$.lookup')='text'
AND length(trim(json_extract(n.body,'$.question')))>0;
PRAGMA user_version=3;
