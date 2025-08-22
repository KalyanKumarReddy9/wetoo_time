import requests
import json

def test_banking_assistance():
    url = "http://localhost:5000/submit_banking_assistance"
    data = {
        "name": "Test Senior",
        "phone": "1234567890", 
        "address": "Test Address, Hyderabad",
        "type": "Withdrawal",
        "time": "2024-01-01 10:00:00",
        "details": "Test banking assistance request"
    }
    
    try:
        response = requests.post(url, json=data, headers={'Content-Type': 'application/json'})
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

def test_student_tasks():
    url = "http://localhost:5000/student_backend/api/tasks/student123"
    
    try:
        response = requests.get(url)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    print("Testing Banking Assistance Submission...")
    if test_banking_assistance():
        print("✅ Banking assistance submission successful!")
    else:
        print("❌ Banking assistance submission failed!")
    
    print("\nTesting Student Tasks Retrieval...")
    if test_student_tasks():
        print("✅ Student tasks retrieval successful!")
    else:
        print("❌ Student tasks retrieval failed!")
