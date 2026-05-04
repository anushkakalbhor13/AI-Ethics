import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app import app
c = app.test_client()
for path in ['/loan','/house','/dataset','/simulator']:
    r = c.get(path)
    s = r.get_data(as_text=True)
    print(path, r.status_code, 'assistant-btn?', 'assistant-btn' in s, 'pageName?', 'pageName' in s, 'datasetInfo?', 'datasetInfo' in s)
