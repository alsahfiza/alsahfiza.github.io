"""Build project-specific Power Query templates. Run from the portfolio root."""
from pathlib import Path
import json
out=Path('_bi-tools/queries')
out.mkdir(exist_ok=True)
for key,info in json.loads(Path('assets/bi/metrics.json').read_text()).items():
 query='''// PROJECT_TITLE
// Website source after deployment. For private testing replace Web.Contents(...) with File.Contents("C:\\Data\\metrics.json").
let
    Source = Json.Document(Web.Contents("https://alsahfiza.github.io", [RelativePath="assets/bi/metrics.json"])),
    Project = Record.Field(Source, "PROJECT_KEY"),
    Series = Table.FromRecords(Project[series]),
    Items = Table.ExpandListColumn(Series, "points"),
    Expanded = Table.ExpandRecordColumn(Items, "points", {"category","value"}, {"Category","Amount"}),
    Typed = Table.TransformColumnTypes(Expanded, {{"metric", type text}, {"unit", type text}, {"Category", type text}, {"Amount", type number}}, "en-US"),
    Labeled = Table.AddColumn(Typed, "Project", each Project[title], type text),
    Output = Table.AddColumn(Labeled, "Scope", each Project[context], type text)
in
    Output
'''.replace('PROJECT_TITLE',info['title']).replace('PROJECT_KEY',key)
 (out/(key+'.pq')).write_text(query)
local=out.parent/'local'
local.mkdir(exist_ok=True)
for f in out.glob('*.pq'):
 text=f.read_text().replace('Web.Contents("https://alsahfiza.github.io", [RelativePath="assets/bi/metrics.json"])',r'File.Contents("C:\Data\metrics.json")')
 (local/f.name).write_text(text)
