import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app import app
c = app.test_client()
r = c.get('/loan')
s = r.get_data(as_text=True)
print('status', r.status_code)
print('has form?', '<form id="loanForm"' in s)
print('has inputs?', 'ApplicantIncome' in s and 'LoanAmount' in s and 'Credit_History' in s)
