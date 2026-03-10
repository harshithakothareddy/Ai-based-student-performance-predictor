from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)
CSV_FILE = 'dataset/student_data.csv'

# Load CSV or create if missing
try:
    data = pd.read_csv(CSV_FILE)
except FileNotFoundError:
    data = pd.DataFrame(columns=['Name','Math','Physics','Chemistry','Attendance','Risk'])
    data.to_csv(CSV_FILE, index=False)

# Train AI model safely
def train_model():
    train_data = data.dropna(subset=['Math','Physics','Chemistry','Attendance','Risk'])
    if len(train_data) < 5:  # Minimum 5 students to train AI
        return None
    X = train_data[['Math','Physics','Chemistry','Attendance']]
    y = train_data['Risk']
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    return model

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Add student
@app.route('/add_student', methods=['GET','POST'])
def add_student():
    global data
    if request.method == 'POST':
        name = request.form['name']
        math = float(request.form['math'])
        physics = float(request.form['physics'])
        chemistry = float(request.form['chemistry'])
        attendance = float(request.form['attendance'])

        # Predict risk
        model = train_model()
        if model:
            # Avoid sklearn warnings by using a dataframe
            input_df = pd.DataFrame(
                [[math, physics, chemistry, attendance]], 
                columns=['Math', 'Physics', 'Chemistry', 'Attendance']
            )
            risk = model.predict(input_df)[0]
        else:
            avg = (math + physics + chemistry) / 3
            if avg >= 80 and attendance >= 85:
                risk = "Low Risk"
            elif avg >= 60:
                risk = "Medium Risk"
            else:
                risk = "High Risk"

        # Add new student
        new_row = pd.DataFrame([[name, math, physics, chemistry, attendance, risk]],
                               columns=['Name','Math','Physics','Chemistry','Attendance','Risk'])
        data = pd.concat([data, new_row], ignore_index=True)
        data.to_csv(CSV_FILE, index=False)

        return redirect(url_for('records'))
        
    return render_template('add_student.html')

# View records
@app.route('/records')
def records():
    # Pass data as dictionary records to template
    return render_template('records.html', students=data.to_dict(orient='records'))

# Dashboard for a student
@app.route('/dashboard/<name>')
def dashboard(name):
    # Get the specific student data
    student_data = data[data['Name'] == name]
    if student_data.empty:
        return redirect(url_for('records'))
        
    student = student_data.iloc[0]
    avg = round((student['Math'] + student['Physics'] + student['Chemistry']) / 3, 2)
    
    return render_template('dashboard.html', student=student, avg=avg)

# Delete individual student
@app.route('/delete_student/<name>', methods=['POST'])
def delete_student(name):
    global data
    data = data[data['Name'] != name]
    data.to_csv(CSV_FILE, index=False)
    return redirect(url_for('records'))

# Delete all students
@app.route('/delete_all', methods=['POST'])
def delete_all():
    global data
    data = data.iloc[0:0]  # keep columns, empty rows
    data.to_csv(CSV_FILE, index=False)
    return redirect(url_for('records'))

if __name__ == '__main__':
    app.run(debug=True)