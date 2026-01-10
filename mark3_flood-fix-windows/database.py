from flask_sqlalchemy import SQLAlchemy
import json

db = SQLAlchemy()

class Resident(db.Model):
    __tablename__ = 'residents'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer)
    address = db.Column(db.String(200))
    medical_conditions = db.Column(db.Text)
    photo_path = db.Column(db.String(200))
    # Storing embedding as JSON string
    _embedding = db.Column("embedding", db.Text)

    @property
    def embedding(self):
        if self._embedding:
            return json.loads(self._embedding)
        return None

    @embedding.setter
    def embedding(self, value):
        if value is not None:
            self._embedding = json.dumps(value)
        else:
            self._embedding = None

def add_resident(name, age, address, medical_conditions, photo_path, embedding):
    """Add a new resident to the database."""
    new_resident = Resident(
        name=name,
        age=age,
        address=address,
        medical_conditions=medical_conditions,
        photo_path=photo_path,
        embedding=embedding
    )
    db.session.add(new_resident)
    db.session.commit()

def get_all_residents():
    """Retrieve all residents from the database."""
    return Resident.query.all()

def delete_resident(resident_id):
    """Delete a resident by ID."""
    resident = Resident.query.get(resident_id)
    if resident:
        db.session.delete(resident)
        db.session.commit()
