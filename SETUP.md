# DocExplorer Lite — Quick Start

## Requirements
- Python 3.10+
- No PostgreSQL needed — uses SQLite

## Setup (5 steps)

```bash
# 1. Create & activate virtual environment
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 2. Install packages
pip install -r requirements.txt

# 3. Copy env file (optional — defaults work for local dev)
cp .env.example .env

# 4. Run migrations
python manage.py migrate

# 5. Start server
python manage.py runserver
```

Open http://127.0.0.1:8000 → Register → Upload a PDF or DOCX.

## URLs

| URL                    | Page               |
|------------------------|--------------------|
| `/`                    | Dashboard          |
| `/upload/`             | Upload document    |
| `/doc/<id>/`           | View + text tabs   |
| `/doc/<id>/delete/`    | Delete confirm     |
| `/register/`           | Register           |
| `/login/`              | Sign in            |
| `/admin/`              | Django admin       |

## Project structure

```
docexplorer_lite/
├── manage.py
├── requirements.txt
├── db.sqlite3              ← created automatically
├── docexplorer_lite/       ← project config (settings, urls, wsgi)
├── app/                    ← single app: models, views, forms, extraction
├── templates/
│   ├── base.html
│   └── app/                ← login, register, dashboard, upload, detail, delete
└── static/css/style.css
```
