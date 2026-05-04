# setup
## first create a virtual enivironment with this 
python -m venv  pneumonia(if not created)

## then to activate the enivironment 
pneumonia\Scripts\activate

## install requirements
pip install -r requirements.txt

## create a database 
CREATE DATABASE pneumonia_detection_db;

## migarte
python manage.py makemigrations
python manage.py migrate

## train model 
### top level 
python models_ml/train_improved.py
(this will take time to train nearly one day prediction will be accurate)

### Intermediate level
python models_ml/train_fast.py
(this will take nearly 3 to 4 hours prediction will be accurate)

### medium level
python models_ml/train_ultrafast.py
(this will be fast nearly 30min )

## createsuperuser
python manage.py createsuperuser

## runserver
then python manage.py runserver

admin is user id and password 