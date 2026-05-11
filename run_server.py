import sys
import os
os.chdir(r"C:\Users\时灰\Desktop\登登编程\airplaneforaerodynamics")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from web.app import app

if __name__ == '__main__':
    print("Starting server on http://127.0.0.1:5000/")
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)