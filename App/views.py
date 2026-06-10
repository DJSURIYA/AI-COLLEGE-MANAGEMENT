from django.shortcuts import render, redirect
from django.urls import reverse_lazy
from django.contrib.auth.views import LoginView, PasswordResetView, PasswordChangeView
from django.contrib import messages
from django.contrib.messages.views import SuccessMessageMixin
from django.views import View
from django.contrib.auth.decorators import login_required 
from django.contrib.auth import logout as auth_logout
import numpy as np
import joblib
from .forms import RegisterForm, LoginForm, UpdateUserForm, UpdateProfileForm
import base64
from io import BytesIO
import seaborn as sns

import matplotlib.pyplot as plt
from django.http import JsonResponse

from django.shortcuts import render
import numpy as np




def home(request):
    return render(request, 'users/home.html')

@login_required(login_url='users-register')


def index(request):
    return render(request, 'app/index.html')
from django.shortcuts import render, redirect
from django.views import View
from django.contrib.auth.views import LoginView
from django.contrib.auth.models import User
from django.contrib import messages
from django.urls import reverse_lazy
from .forms import RegisterForm, LoginForm


class RegisterView(View):
    form_class = RegisterForm
    template_name = 'users/register.html'

    def dispatch(self, request, *args, **kwargs):
        if request.user.is_authenticated:
            return redirect('/')
        return super().dispatch(request, *args, **kwargs)

    def get(self, request):
        form = self.form_class()
        return render(request, self.template_name, {'form': form})

    def post(self, request):
        form = self.form_class(request.POST)

        if form.is_valid():
            user = form.save()     # Profile will be auto-created by SIGNALS
            messages.success(request, f'Account created for {user.username}')
            return redirect('login')

        return render(request, self.template_name, {'form': form})


class CustomLoginView(LoginView):
    form_class = LoginForm
    template_name = 'users/login.html'
    redirect_authenticated_user = True

    def form_valid(self, form):
        remember_me = form.cleaned_data.get("remember_me")

        if not remember_me:
            self.request.session.set_expiry(0)

        return super().form_valid(form)

    def get_success_url(self):
        return reverse_lazy('test3')



class ResetPasswordView(SuccessMessageMixin, PasswordResetView):
    template_name = 'users/password_reset.html'
    email_template_name = 'users/password_reset_email.html'
    subject_template_name = 'users/password_reset_subject'
    success_message = "We've emailed you instructions for setting your password, " \
                      "if an account exists with the email you entered. You should receive them shortly." \
                      " If you don't receive an email, " \
                      "please make sure you've entered the address you registered with, and check your spam folder."
    success_url = reverse_lazy('users-home')


class ChangePasswordView(SuccessMessageMixin, PasswordChangeView):
    template_name = 'users/change_password.html'
    success_message = "Successfully Changed Your Password"
    success_url = reverse_lazy('users-home')

from .models import Profile

def profile(request):
    user = request.user
    # Ensure the user has a profile
    if not hasattr(user, 'profile'):
        Profile.objects.create(user=user)
    
    if request.method == 'POST':
        user_form = UpdateUserForm(request.POST, instance=request.user)
        profile_form = UpdateProfileForm(request.POST, request.FILES, instance=request.user.profile)

        if user_form.is_valid() and profile_form.is_valid():
            user_form.save()
            profile_form.save()
            messages.success(request, 'Your profile is updated successfully')
            return redirect(to='users-profile')
    else:
        user_form = UpdateUserForm(instance=request.user)
        profile_form = UpdateProfileForm(instance=request.user.profile)

    return render(request, 'users/profile.html', {'user_form': user_form, 'profile_form': profile_form})

def logout_view(request):  
    auth_logout(request)
    return redirect('/')








import os
import cv2
import queue
import threading
import pyttsx3
import datetime
import joblib
from cachetools import TTLCache
from django.shortcuts import render, redirect, get_object_or_404
from django.http import HttpResponseRedirect, HttpResponse
from django.urls import reverse
from django.utils import timezone
from django.contrib import messages
from django.contrib.auth.models import User
import face_recognition

from .models import Employee, Student, Attendance, Detected, FaceRecognitionLog
from .forms import EmployeeForm
from .facerec.faster_video_stream import stream
from .facerec.click_photos import click
from .facerec.train_faces import trainer
import os
import cv2
import queue
import threading
import pyttsx3
from django.utils import timezone
from cachetools import TTLCache
import joblib
import face_recognition

from .models import Student, Attendance, FaceRecognitionLog

# ---------------- Cache ----------------
cache = TTLCache(maxsize=20, ttl=60)

# ------------------ IDENTIFY AND SAVE ATTENDANCE ------------------
import os
import io
from django.utils import timezone
from django.core.files.base import ContentFile
from PIL import Image
from .models import Student, Attendance, FaceRecognitionLog
from cachetools import TTLCache
import cv2



# Cache to prevent multiple markings
cache = TTLCache(maxsize=20, ttl=60)

def select_period(request):
    return render(request, 'app/select_period.html', {'periods': range(1, 8)})




def identify1(frame, name, buf, buf_length, known_conf, period):
    if name in cache:
        return

    count = sum(ele.count(name) for ele in buf)
    if count >= known_conf:
        timestamp = timezone.now()
        date_today = timestamp.date()
        time_now = timestamp.time()

        print(f"✅ Detected: {name} at {timestamp}")
        cache[name] = 'detected'

        # Save image
        detected_folder = "media/attendance_photos"
        os.makedirs(detected_folder, exist_ok=True)

        filename = f"{name}_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
        image_path = os.path.join(detected_folder, filename)
        media_path = os.path.join("attendance_photos", filename)

        cv2.imwrite(image_path, frame)

        # Save attendance
        try:
            student = Student.objects.get(name=name)

            already_marked = Attendance.objects.filter(student=student, date=date_today, period=period).exists()
            if not already_marked:
                Attendance.objects.create(
                    student=student,
                    date=date_today,
                    period=period,  # save period
                    time=time_now,
                    status='Present',
                    photo=media_path
                )
                print(f"📅 Attendance marked for {name}, Period {period} at {time_now}")
            else:
                print(f"🟡 {name} already marked for Period {period} today.")

            # Save log
            FaceRecognitionLog.objects.create(name=name)

        except Student.DoesNotExist:
            print(f"⚠️ No matching student found for {name}")
        except Exception as e:
            print(f"❌ Error saving attendance for {name}: {e}")


# ------------------ PREDICT FACES ------------------
def predict(rgb_frame, knn_clf=None, model_path=None, distance_threshold=0.5):
    if knn_clf is None and model_path is None:
        raise Exception("Must supply KNN classifier either via knn_clf or model_path")
    if knn_clf is None:
        with open(model_path, 'rb') as f:
            knn_clf = joblib.load(f)

    face_locations = face_recognition.face_locations(rgb_frame, number_of_times_to_upsample=2)
    if len(face_locations) == 0:
        return []

    encodings = face_recognition.face_encodings(rgb_frame, known_face_locations=face_locations)
    closest_distances = knn_clf.kneighbors(encodings, n_neighbors=1)
    are_matches = [closest_distances[0][i][0] <= distance_threshold for i in range(len(face_locations))]

    return [(pred, loc) if rec else ("unknown", loc)
            for pred, loc, rec in zip(knn_clf.predict(encodings), face_locations, are_matches)]



# from django.shortcuts import render
# from django.http import HttpResponse
# from django.utils import timezone
# from django.core.mail import send_mail   # ✅ ADDED
# from django.conf import settings         # ✅ ADDED
# import cv2
# import os
# import threading
# import queue
# import joblib
# import pyttsx3
# import face_recognition

# from .models import Student, Attendance, FaceRecognitionLog



# # ✅ NEW FUNCTION ADDED (ABSENT EMAIL SENDER)
# from django.core.mail import send_mail
# from django.conf import settings

# def send_absent_emails(period):
#     today = timezone.now().date()
#     students = Student.objects.all()

#     for student in students:
#         is_present = Attendance.objects.filter(
#             student=student,
#             date=today,
#             period=period
#         ).exists()

#         if not is_present and student.email:

#             subject = f"Absent Notification - Period {period}"
#             message = f"""
# Dear {student.name},

# You were marked ABSENT for Period {period} on {today}.

# If this is incorrect, please contact administration.

# Regards,
# Attendance System
# """

#             send_mail(
#                 subject,
#                 message,
#                 settings.DEFAULT_FROM_EMAIL,
#                 [student.email],
#                 fail_silently=False,
#             )



# def identify_faces(video_capture, period):

#     cache = {}  # prevents duplicate attendance
#     buf_length = 10
#     buf = [[] for _ in range(buf_length)]
#     i = 0

#     # --------------- Speech Engine -----------------
#     engine = pyttsx3.init()
#     engine.setProperty('rate', 170)
#     engine.setProperty('volume', 1.0)

#     speech_queue = queue.Queue()

#     def speak_worker():
#         while True:
#             text = speech_queue.get()
#             if text is None:
#                 break
#             engine.say(text)
#             engine.runAndWait()
#             speech_queue.task_done()

#     threading.Thread(target=speak_worker, daemon=True).start()

#     def speak_text(text):
#         speech_queue.put(text)

#     # --------------- Load Face Model ----------------
#     try:
#         model_path = os.path.join("app", "facerec", "models", "trained_model.clf")
#         with open(model_path, "rb") as f:
#             knn_clf = joblib.load(f)
#     except Exception as e:
#         print("❌ Model Load Error:", e)
#         return

#     # --------------- Start Loop ---------------------
#     while True:
#         ret, frame = video_capture.read()
#         if not ret:
#             break

#         # Resize for speed
#         small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
#         rgb_frame = small_frame[:, :, ::-1]

#         face_locations = face_recognition.face_locations(rgb_frame)
#         encodings = face_recognition.face_encodings(rgb_frame, face_locations)

#         current_names = []

#         for face_encoding, (top, right, bottom, left) in zip(encodings, face_locations):

#             distances, _ = knn_clf.kneighbors([face_encoding])
#             name = knn_clf.predict([face_encoding])[0] if distances[0][0] < 0.5 else "unknown"
#             current_names.append(name)

#             top *= 4; right *= 4; bottom *= 4; left *= 4

#             cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
#             cv2.putText(frame, name, (left, bottom + 20),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

#             # --------------- Attendance Logic ----------------
#             if name != "unknown" and name not in cache:

#                 timestamp = timezone.now()
#                 date_today = timestamp.date()
#                 time_now = timestamp.time()

#                 student = Student.objects.filter(name=name).first()

#                 if student and not Attendance.objects.filter(
#                         student=student, date=date_today, period=period).exists():

#                     folder = "media/attendance_photos"
#                     os.makedirs(folder, exist_ok=True)

#                     filename = f"{name}_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
#                     image_path = os.path.join(folder, filename)
#                     cv2.imwrite(image_path, frame)

#                     Attendance.objects.create(
#                         student=student,
#                         date=date_today,
#                         period=period,
#                         time=time_now,
#                         status="Present",
#                         photo=f"attendance_photos/{filename}"
#                     )

#                     FaceRecognitionLog.objects.create(name=name)
#                     cache[name] = True

#                     speak_text(f"Hello {name}")

#         buf[i] = current_names
#         i = (i + 1) % buf_length

#         cv2.imshow("Face Recognition", frame)
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     speech_queue.put(None)
#     video_capture.release()
#     cv2.destroyAllWindows()



# def identify(request):

#     if "period" not in request.GET:
#         periods = [1, 2, 3, 4, 5, 6, 7]
#         return render(request, "app/select_period.html", {"periods": periods})

#     period = int(request.GET.get("period"))

#     video_capture = cv2.VideoCapture(0)

#     if not video_capture.isOpened():
#         return render(request, "app/select_period.html", {
#             "periods": [1,2,3,4,5,6,7],
#             "message": "❌ Camera connection failed!"
#         })


#     identify_faces(video_capture, period)


#     send_absent_emails(period)

#     video_capture.release()
#     cv2.destroyAllWindows()

#     return render(request, "app/select_period.html", {
#         "periods": [1,2,3,4,5,6,7],
#         "message": "✅ Attendance Marked Successfully!"
#     })


# from django.shortcuts import render
# from django.http import HttpResponse
# from django.utils import timezone
# from django.core.mail import send_mail
# from django.conf import settings
# import cv2
# import os
# import threading
# import queue
# import joblib
# import pyttsx3
# import face_recognition

# from .models import Student, Attendance, FaceRecognitionLog


# # ✅ UPDATED FUNCTION (ABSENT + FINAL PERCENTAGE MAIL)
# def send_absent_emails(period):

#     today = timezone.now().date()
#     students = Student.objects.all()

#     for student in students:

#         attendance_today = Attendance.objects.filter(
#             student=student,
#             date=today
#         )

#         present_count = attendance_today.filter(status="Present").count()
#         total_periods = 7
#         attendance_percentage = round((present_count / total_periods) * 100) if total_periods else 0

#         is_present = Attendance.objects.filter(
#             student=student,
#             date=today,
#             period=period
#         ).exists()

#         # ---------------- ABSENT MAIL ----------------
#         if not is_present and student.email:

#             subject = f"Absent Notification - Period {period}"
#             message = f"""
# Dear {student.name},

# You were marked ABSENT for Period {period} on {today}.

# If this is incorrect, please contact administration.

# Regards,
# Attendance System
# """

#             send_mail(
#                 subject,
#                 message,
#                 settings.DEFAULT_FROM_EMAIL,
#                 [student.email],
#                 fail_silently=False,
#             )

#         # ---------------- FINAL DAILY REPORT AFTER PERIOD 7 ----------------
#         if period == 7 and student.email:

#             subject = "Today's Attendance Report"

#             message = f"""
# Dear {student.name},

# Today's Attendance Summary ({today})

# Total Periods : 7
# Present Periods : {present_count}

# Attendance Percentage : {attendance_percentage}%

# Regards,
# Smart Attendance System
# """

#             send_mail(
#                 subject,
#                 message,
#                 settings.DEFAULT_FROM_EMAIL,
#                 [student.email],
#                 fail_silently=False,
#             )


# def identify_faces(video_capture, period):

#     cache = {}
#     buf_length = 10
#     buf = [[] for _ in range(buf_length)]
#     i = 0

#     engine = pyttsx3.init()
#     engine.setProperty('rate', 170)
#     engine.setProperty('volume', 1.0)

#     speech_queue = queue.Queue()

#     def speak_worker():
#         while True:
#             text = speech_queue.get()
#             if text is None:
#                 break
#             engine.say(text)
#             engine.runAndWait()
#             speech_queue.task_done()

#     threading.Thread(target=speak_worker, daemon=True).start()

#     def speak_text(text):
#         speech_queue.put(text)

#     try:
#         model_path = os.path.join("app", "facerec", "models", "trained_model.clf")
#         with open(model_path, "rb") as f:
#             knn_clf = joblib.load(f)
#     except Exception as e:
#         print("❌ Model Load Error:", e)
#         return

#     while True:
#         ret, frame = video_capture.read()
#         if not ret:
#             break

#         small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
#         rgb_frame = small_frame[:, :, ::-1]

#         face_locations = face_recognition.face_locations(rgb_frame)
#         encodings = face_recognition.face_encodings(rgb_frame, face_locations)

#         current_names = []

#         for face_encoding, (top, right, bottom, left) in zip(encodings, face_locations):

#             distances, _ = knn_clf.kneighbors([face_encoding])
#             name = knn_clf.predict([face_encoding])[0] if distances[0][0] < 0.5 else "unknown"
#             current_names.append(name)

#             top *= 4; right *= 4; bottom *= 4; left *= 4

#             cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
#             cv2.putText(frame, name, (left, bottom + 20),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

#             if name != "unknown" and name not in cache:

#                 timestamp = timezone.now()
#                 date_today = timestamp.date()
#                 time_now = timestamp.time()

#                 student = Student.objects.filter(name=name).first()

#                 if student and not Attendance.objects.filter(
#                         student=student, date=date_today, period=period).exists():

#                     folder = "media/attendance_photos"
#                     os.makedirs(folder, exist_ok=True)

#                     filename = f"{name}_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
#                     image_path = os.path.join(folder, filename)
#                     cv2.imwrite(image_path, frame)

#                     Attendance.objects.create(
#                         student=student,
#                         date=date_today,
#                         period=period,
#                         time=time_now,
#                         status="Present",
#                         photo=f"attendance_photos/{filename}"
#                     )

#                     FaceRecognitionLog.objects.create(name=name)
#                     cache[name] = True

#                     speak_text(f"Hello {name}")

#         buf[i] = current_names
#         i = (i + 1) % buf_length

#         cv2.imshow("Face Recognition", frame)
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     speech_queue.put(None)
#     video_capture.release()
#     cv2.destroyAllWindows()


# def identify(request):

#     if "period" not in request.GET:
#         periods = [1, 2, 3, 4, 5, 6, 7]
#         return render(request, "app/select_period.html", {"periods": periods})

#     period = int(request.GET.get("period"))

#     video_capture = cv2.VideoCapture(0)

#     if not video_capture.isOpened():
#         return render(request, "app/select_period.html", {
#             "periods": [1,2,3,4,5,6,7],
#             "message": "❌ Camera connection failed!"
#         })

#     identify_faces(video_capture, period)

#     # ✅ Send absent + final report
#     send_absent_emails(period)

#     video_capture.release()
#     cv2.destroyAllWindows()

#     return render(request, "app/select_period.html", {
#         "periods": [1,2,3,4,5,6,7],
#         "message": "✅ Attendance Marked Successfully!"
#     })


from django.shortcuts import render
from django.http import HttpResponse
from django.utils import timezone
from django.core.mail import send_mail
from django.conf import settings
import cv2
import os
import threading
import queue
import joblib
import pyttsx3
import face_recognition
from datetime import timedelta
import calendar

from .models import Student, Attendance, FaceRecognitionLog


# ---------------- EMAIL FUNCTION ----------------
def send_absent_emails(period):

    today = timezone.now().date()
    students = Student.objects.all()

    for student in students:

        attendance_today = Attendance.objects.filter(
            student=student,
            date=today
        )

        present_count = attendance_today.filter(status="Present").count()
        total_periods = 7
        daily_percentage = round((present_count / total_periods) * 100) if total_periods else 0

        is_present = Attendance.objects.filter(
            student=student,
            date=today,
            period=period
        ).exists()

        # -------- ABSENT MAIL --------
        if not is_present and student.email:

            subject = f"Absent Notification - Period {period}"

            message = f"""
Dear {student.name},

You were marked ABSENT for Period {period} on {today}.

Regards,
Attendance System
"""

            send_mail(
                subject,
                message,
                settings.DEFAULT_FROM_EMAIL,
                [student.email],
                fail_silently=False,
            )

        # -------- DAILY REPORT --------
        if period == 7 and student.email:

            subject = "Today's Attendance Report"

            message = f"""
Dear {student.name},

Today's Attendance Summary ({today})

Total Periods : 7
Present Periods : {present_count}

Attendance Percentage : {daily_percentage}%

Regards,
Smart Attendance System
"""

            send_mail(
                subject,
                message,
                settings.DEFAULT_FROM_EMAIL,
                [student.email],
                fail_silently=False,
            )

        # -------- WEEKLY REPORT (Sunday) --------
        if period == 7 and today.weekday() == 6 and student.email:

            start_week = today - timedelta(days=6)

            week_records = Attendance.objects.filter(
                student=student,
                date__range=[start_week, today],
                status="Present"
            ).count()

            weekly_total = 7 * 7
            weekly_percentage = round((week_records / weekly_total) * 100) if weekly_total else 0

            subject = "Weekly Attendance Report"

            message = f"""
Dear {student.name},

Weekly Attendance Report

Week : {start_week} to {today}

Attendance Percentage : {weekly_percentage}%

Regards,
Smart Attendance System
"""

            send_mail(
                subject,
                message,
                settings.DEFAULT_FROM_EMAIL,
                [student.email],
                fail_silently=False,
            )

        # -------- MONTHLY REPORT --------
        last_day = calendar.monthrange(today.year, today.month)[1]

        if period == 7 and today.day == last_day and student.email:

            month_records = Attendance.objects.filter(
                student=student,
                date__year=today.year,
                date__month=today.month,
                status="Present"
            ).count()

            monthly_total = last_day * 7
            monthly_percentage = round((month_records / monthly_total) * 100) if monthly_total else 0

            subject = "Monthly Attendance Report"

            message = f"""
Dear {student.name},

Monthly Attendance Report

Month : {today.strftime('%B %Y')}

Attendance Percentage : {monthly_percentage}%

Regards,
Smart Attendance System
"""

            send_mail(
                subject,
                message,
                settings.DEFAULT_FROM_EMAIL,
                [student.email],
                fail_silently=False,
            )


# ---------------- FACE RECOGNITION ----------------
def identify_faces(video_capture, period):

    cache = {}
    buf_length = 10
    buf = [[] for _ in range(buf_length)]
    i = 0

    engine = pyttsx3.init()
    engine.setProperty('rate', 170)
    engine.setProperty('volume', 1.0)

    speech_queue = queue.Queue()

    def speak_worker():
        while True:
            text = speech_queue.get()
            if text is None:
                break
            engine.say(text)
            engine.runAndWait()
            speech_queue.task_done()

    threading.Thread(target=speak_worker, daemon=True).start()

    def speak_text(text):
        speech_queue.put(text)

    try:
        model_path = os.path.join("app", "facerec", "models", "trained_model.clf")
        with open(model_path, "rb") as f:
            knn_clf = joblib.load(f)
    except Exception as e:
        print("❌ Model Load Error:", e)
        return

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_frame = small_frame[:, :, ::-1]

        face_locations = face_recognition.face_locations(rgb_frame)
        encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        current_names = []

        for face_encoding, (top, right, bottom, left) in zip(encodings, face_locations):

            distances, _ = knn_clf.kneighbors([face_encoding])
            name = knn_clf.predict([face_encoding])[0] if distances[0][0] < 0.5 else "unknown"
            current_names.append(name)

            top *= 4; right *= 4; bottom *= 4; left *= 4

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, bottom + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            if name != "unknown" and name not in cache:

                timestamp = timezone.now()
                date_today = timestamp.date()
                time_now = timestamp.time()

                student = Student.objects.filter(name=name).first()

                if student and not Attendance.objects.filter(
                        student=student, date=date_today, period=period).exists():

                    folder = "media/attendance_photos"
                    os.makedirs(folder, exist_ok=True)

                    filename = f"{name}_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
                    image_path = os.path.join(folder, filename)
                    cv2.imwrite(image_path, frame)

                    Attendance.objects.create(
                        student=student,
                        date=date_today,
                        period=period,
                        time=time_now,
                        status="Present",
                        photo=f"attendance_photos/{filename}"
                    )

                    FaceRecognitionLog.objects.create(name=name)
                    cache[name] = True

                    speak_text(f"Hello {name}")

        buf[i] = current_names
        i = (i + 1) % buf_length

        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    speech_queue.put(None)
    video_capture.release()
    cv2.destroyAllWindows()


# ---------------- VIEW ----------------
def identify(request):

    if "period" not in request.GET:
        periods = [1, 2, 3, 4, 5, 6, 7]
        return render(request, "app/select_period.html", {"periods": periods})

    period = int(request.GET.get("period"))

    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        return render(request, "app/select_period.html", {
            "periods": [1,2,3,4,5,6,7],
            "message": "❌ Camera connection failed!"
        })

    identify_faces(video_capture, period)

    send_absent_emails(period)

    video_capture.release()
    cv2.destroyAllWindows()

    return render(request, "app/select_period.html", {
        "periods": [1,2,3,4,5,6,7],
        "message": "✅ Attendance Marked Successfully!"
    })























def database(request):
    logs = FaceRecognitionLog.objects.all()
    return render(request, 'app/database.html', {'logs': logs})

def video_stream(request):
    stream()
    return HttpResponseRedirect(reverse('test3'))


















import threading
from django.http import JsonResponse
from App.facerec import train_faces

# Global variable to track training progress
TRAIN_PROGRESS = {
    'running': False,
    'percent': 0,
    'stop': False
}

def train_model(request):
    if request.method == "POST":
        if TRAIN_PROGRESS['running']:
            return JsonResponse({'status': 'already_running'})

        TRAIN_PROGRESS['running'] = True
        TRAIN_PROGRESS['percent'] = 0
        TRAIN_PROGRESS['stop'] = False   # RESET STOP FLAG

        def run_training():
            import os
            from face_recognition.face_recognition_cli import image_files_in_folder

            train_dir = "app/facerec/dataset"
            class_dirs = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]

            total_images = sum(len(image_files_in_folder(os.path.join(train_dir, d))) for d in class_dirs)

            # Patch encoder for progress tracking
            import face_recognition
            original_face_encodings = face_recognition.face_encodings

            processed = 0
            def patched_face_encodings(*args, **kwargs):
                nonlocal processed

                # Check if user requested stop
                if TRAIN_PROGRESS['stop']:
                    raise Exception("Training Cancelled")

                encs = original_face_encodings(*args, **kwargs)
                processed += 1

                if total_images > 0:
                    TRAIN_PROGRESS['percent'] = int(processed / total_images * 100)

                return encs

            face_recognition.face_encodings = patched_face_encodings

            try:
                train_faces.trainer()  # Call your original training file
            except Exception as e:
                print("Training interrupted:", e)
            finally:
                face_recognition.face_encodings = original_face_encodings
                TRAIN_PROGRESS['running'] = False
                if not TRAIN_PROGRESS['stop']:
                    TRAIN_PROGRESS['percent'] = 100

        threading.Thread(target=run_training).start()
        return JsonResponse({'status': 'started'})


def train_status(request):
    return JsonResponse({
        'running': TRAIN_PROGRESS['running'],
        'percent': TRAIN_PROGRESS['percent']
    })


def stop_training(request):
    TRAIN_PROGRESS['stop'] = True
    return JsonResponse({"status": "stopping"})







def detected(request):
    date_formatted = datetime.datetime.today().date()
    date = request.GET.get('search_box', None)
    if date:
        date_formatted = datetime.datetime.strptime(date, "%Y-%m-%d").date()
    det_list = Detected.objects.filter(time_stamp__date=date_formatted).order_by('-time_stamp')
    return render(request, 'app/detected.html', {'det_list': det_list, 'date': date_formatted})


from django.http import HttpResponse
from django.shortcuts import render, redirect
from django.contrib.auth.models import User
from .models import Student

def add_emp(request):
    if request.method == "POST":

        username = request.POST.get("username")
        email = request.POST.get("email")
        password = request.POST.get("password")
        student_id = request.POST.get("student_id")
        full_name = request.POST.get("name")
        department = request.POST.get("department")
        year = request.POST.get("year")

        # Basic validation
        if not username or not password or not email:
            return HttpResponse("Username, Email and Password are required")

        # Check duplicate username
        if User.objects.filter(username=username).exists():
            return HttpResponse("Username already exists")

        # Check duplicate student ID
        if Student.objects.filter(student_id=student_id).exists():
            return HttpResponse("Student ID already exists")

        # ✅ VERY IMPORTANT (check Student email)
        if Student.objects.filter(email=email).exists():
            return HttpResponse("Email already exists")

        try:
            # Create User (login account)
            user = User.objects.create_user(
                username=username,
                password=password,
                first_name=full_name
            )

            # Create Student WITH EMAIL
            Student.objects.create(
                user=user,
                student_id=student_id,
                name=full_name,
                department=department,
                year=year,
                email=email   # ✅ MUST PASS THIS
            )

        except Exception as e:
            return HttpResponse(f"Error: {e}")

        return redirect("add_photos")

    return render(request, "app/add_emp.html")


def add_photos(request):
    students = Student.objects.all()
    return render(request, "app/add_photos.html", {"students": students})

def click_photos(request, emp_id):
    cam = cv2.VideoCapture(0)
    student = get_object_or_404(Student, student_id=emp_id)
    folder = f"app/facerec/dataset/{student.name}_{student.student_id}"
    os.makedirs(folder, exist_ok=True)
    count = 0
    while True:
        ret, frame = cam.read()
        cv2.imshow("Capture Photos - Press SPACE", frame)
        key = cv2.waitKey(1)
        if key == 32:
            img_path = f"{folder}/{count}.jpg"
            cv2.imwrite(img_path, frame)
            count += 1
            print("Saved:", img_path)
        elif key == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()
    return HttpResponseRedirect(reverse('add_photos'))

from django.contrib.auth.decorators import login_required

@login_required(login_url='login')
def test3(request):
    return render(request, 'users/home.html')
















from django.shortcuts import render
from django.utils import timezone
from .models import Student, Attendance

from datetime import date
from django.utils import timezone


def attendance_history(request):
    # Get date from GET parameters, default to today
    selected_date_str = request.GET.get('date')
    if selected_date_str:
        selected_date = timezone.datetime.strptime(selected_date_str, "%Y-%m-%d").date()
    else:
        selected_date = timezone.now().date()

    selected_period = int(request.GET.get('period', 1))
    students = Student.objects.all()
    attendance_today = Attendance.objects.filter(date=selected_date, period=selected_period)

    attendance_data = []
    present_count = 0
    absent_count = 0

    for student in students:
        record = attendance_today.filter(student=student).first()
        if record:
            record.is_today = (selected_date == timezone.now().date())
            attendance_data.append(record)
            if record.status == "Present":
                present_count += 1
            else:
                absent_count += 1
        else:
            absent_record = Attendance(
                student=student,
                date=selected_date,
                period=selected_period,
                time=None,
                status="Absent",
                photo=None
            )
            absent_record.is_today = (selected_date == timezone.now().date())
            attendance_data.append(absent_record)
            absent_count += 1

    total_count = present_count + absent_count

    # Prepare months and years for download modal
    months = range(1, 13)
    current_year = timezone.now().year
    years = range(current_year - 5, current_year + 1)  # last 5 years

    context = {
        'attendance_records': attendance_data,
        'present_count': present_count,
        'absent_count': absent_count,
        'total_count': total_count,
        'selected_period': selected_period,
        'selected_date': selected_date,
        'periods': range(1, 8),
        'months': months,
        'years': years,
    }
    return render(request, 'app/attendance_history.html', context)

from django.http import HttpResponse
from django.utils import timezone
from datetime import timedelta, date
from .models import Attendance, Student
import csv

from django.http import HttpResponse
from django.utils import timezone
from datetime import timedelta, date
from .models import Attendance, Student
import csv


def download_attendance(request):
    option = request.GET.get('option', 'today')
    today = timezone.now().date()

    # ----------------------------
    # Determine date range
    # ----------------------------
    if option == 'today':
        start_date = end_date = today

    elif option == 'this_month':
        start_date = today.replace(day=1)
        end_date = today

    elif option == 'select_month':
        year = int(request.GET.get('year', today.year))
        month = int(request.GET.get('month', today.month))
        start_date = date(year, month, 1)

        # last day of selected month
        if month == 12:
            end_date = date(year, 12, 31)
        else:
            end_date = date(year, month + 1, 1) - timedelta(days=1)

    elif option == 'full':
        first = Attendance.objects.order_by("date").first()
        start_date = first.date if first else today
        end_date = today

    else:
        start_date = end_date = today

    # ----------------------------
    # Prepare CSV File
    # ----------------------------
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="attendance_period_wise.csv"'

    writer = csv.writer(response)

    TOTAL_PERIODS = 7  # PERIOD 1 to 7

    # CSV Header Row
    header = ["Student ID", "Student Name", "Date", "Time"]
    for p in range(1, TOTAL_PERIODS + 1):
        header.append(f"Period {p}")
    writer.writerow(header)

    students = Student.objects.all()

    # ----------------------------
    # Loop through every date
    # ----------------------------
    curr = start_date
    while curr <= end_date:

        # attendance of current day (all students)
        day_records = Attendance.objects.filter(date=curr)

        for student in students:
            row = [
                student.student_id,
                student.name,
                curr,
                ""  # default empty time
            ]

            # Default all periods = Absent
            period_status = {p: "Absent" for p in range(1, TOTAL_PERIODS + 1)}

            # Fetch attendance of only this student
            recs = day_records.filter(student=student)

            student_time = ""

            for rec in recs:
                try:
                    # Convert period to integer
                    period_no = int(rec.period)
                except:
                    continue

                if period_no in period_status:
                    period_status[period_no] = rec.status

                # Save the first Present time
                if rec.status == "Present" and student_time == "":
                    student_time = rec.time

            # Put time in row
            row[3] = student_time if student_time else ""

            # Append all period statuses
            for p in range(1, TOTAL_PERIODS + 1):
                row.append(period_status[p])

            writer.writerow(row)

        curr += timedelta(days=1)

    return response








from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from .models import ODRequest

@login_required
def teacher_od_requests(request):

    # Base Query
    requests_list = ODRequest.objects.all().order_by("-applied_on")

    # --------------------------
    # GET FILTER PARAMETERS
    # --------------------------
    status_filter = request.GET.get("status")
    date_filter = request.GET.get("date")
    student_search = request.GET.get("student")

    # --------------------------
    # APPLY STATUS FILTER
    # --------------------------
    if status_filter and status_filter != "All":
        requests_list = requests_list.filter(status=status_filter)

    # --------------------------
    # APPLY DATE FILTER
    # --------------------------
    if date_filter:
        requests_list = requests_list.filter(date=date_filter)

    # --------------------------
    # APPLY STUDENT NAME SEARCH
    # --------------------------
    if student_search:
        requests_list = requests_list.filter(student__name__icontains=student_search)

    # --------------------------
    # APPROVE / REJECT ACTION
    # --------------------------
    if request.method == "POST":
        req_id = request.POST.get("req_id")
        action = request.POST.get("action")  # "Approved" or "Rejected"
        od = ODRequest.objects.get(id=req_id)
        od.status = action
        od.save()
        return redirect("teacher-od-requests")  # Prevent form re-submit

    # Count for Cards
    pending_count = ODRequest.objects.filter(status="Pending").count()
    approved_count = ODRequest.objects.filter(status="Approved").count()
    rejected_count = ODRequest.objects.filter(status="Rejected").count()
    total_requests = ODRequest.objects.count()

    context = {
        "requests": requests_list,
        "pending_count": pending_count,
        "approved_count": approved_count,
        "rejected_count": rejected_count,
        "total_requests": total_requests,
    }

    return render(request, "students/od_requests.html", context)



from django.shortcuts import render, redirect
from django.contrib import messages
from App.models import Student
from .models import Marksheet

def upload_marksheet(request):
    if request.method == "POST":
        student_id = request.POST.get("student_id")
        file = request.FILES.get("marksheet")
        exam_type = request.POST.get("exam_type")

        if not student_id or not file or not exam_type:
            messages.error(request, "Please select a student, exam type, and upload a file.")
            return redirect("upload_marksheet")

        try:
            student = Student.objects.get(student_id=student_id)
        except Student.DoesNotExist:
            messages.error(request, "Invalid Student ID.")
            return redirect("upload_marksheet")

        # Save marksheet (without uploaded_by)
        Marksheet.objects.create(
            student=student,
            marksheet_file=file,
            exam_type=exam_type
        )

        messages.success(request, f"Marksheet uploaded successfully for {student.name}")
        return redirect("upload_marksheet")

    students = Student.objects.all()
    return render(request, "app/upload_marksheet.html", {"students": students})














































































# STUDENT LOGIN


from django.contrib.auth import authenticate, login
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import render, redirect
from datetime import date

from .models import Student, Attendance


# ------------------------------------------------------
#                 STUDENT LOGIN
# ------------------------------------------------------
def student_login(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')

        user = authenticate(username=username, password=password)

        if user is not None:

            # 🔥 Check if linked to Student table
            try:
                student = Student.objects.get(user=user)
            except Student.DoesNotExist:
                messages.error(request, "This account is not linked to a student profile.")
                return redirect('student-login')

            login(request, user)
            return redirect('student_dashboard')

        else:
            messages.error(request, "Invalid username or password")

    return render(request, 'students/student_login.html')





# from datetime import date
# from django.shortcuts import render, redirect
# from django.contrib import messages
# from django.contrib.auth.decorators import login_required
# from .models import Student, Attendance, ODRequest, Marksheet
# from App.models import Event, Participation  
# @login_required
# def student_dashboard(request):
#     student = Student.objects.get(user=request.user)

#     # ------------------- DATE FILTER -------------------
#     selected_date = request.GET.get("date")
#     if selected_date:
#         selected_date_obj = date.fromisoformat(selected_date)
#     else:
#         selected_date_obj = date.today()

#     # ------------------- ATTENDANCE -------------------
#     PERIODS = range(1, 8)
#     attendance_records = Attendance.objects.filter(student=student, date=selected_date_obj)

#     attendance_display = []
#     for p in PERIODS:
#         record = attendance_records.filter(period=str(p)).first()
#         if record:
#             attendance_display.append(record)
#         else:
#             attendance_display.append(Attendance(
#                 student=student,
#                 date=selected_date_obj,
#                 period=str(p),
#                 status="Absent"
#             ))

#     total_present = sum(1 for r in attendance_display if r.status == "Present")
#     total_absent = sum(1 for r in attendance_display if r.status == "Absent")
#     total_periods = len(attendance_display)
#     attendance_percentage = round((total_present / total_periods) * 100) if total_periods else 0

#     # ------------------- MONTHLY RECORDS -------------------
#     monthly_records = Attendance.objects.filter(
#         student=student,
#         date__year=selected_date_obj.year,
#         date__month=selected_date_obj.month
#     ).order_by('-date', '-period')

#     # ------------------- OD SECTION -------------------
#     od_requests = ODRequest.objects.filter(student=student).order_by('-applied_on')

#     # ------------------- MARKSHEET SECTION -------------------
#     marksheets = Marksheet.objects.filter(student=student).order_by("-uploaded_at")

#     # ------------------- EVENTS SECTION -------------------
#     events = Event.objects.all().order_by('-event_datetime')

#     now = timezone.now()
#     for e in events:
#         e.event_over = now > e.event_datetime  # ✔ Add event_over flag

#     joined_event_ids = Participation.objects.filter(student=student).values_list(
#         "event_id", flat=True
#     )

#     context = {
#         "student": student,
#         "records": attendance_display,
#         "all_records": monthly_records,
#         "total_present": total_present,
#         "total_absent": total_absent,
#         "attendance_percentage": attendance_percentage,
#         "selected_date": selected_date_obj,

#         # OD & MARKS
#         "od_requests": od_requests,
#         "marksheets": marksheets,
#         "periods": PERIODS,

#         # EVENTS
#         "events": events,
#         "joined_event_ids": joined_event_ids,
#     }

#     return render(request, "students/student_dashboard.html", context)




from datetime import date, timedelta
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.utils import timezone
from .models import Student, Attendance, ODRequest, Marksheet
from App.models import Event, Participation  


@login_required
def student_dashboard(request):
    student = Student.objects.get(user=request.user)

    # ------------------- DATE FILTER -------------------
    selected_date = request.GET.get("date")
    if selected_date:
        selected_date_obj = date.fromisoformat(selected_date)
    else:
        selected_date_obj = date.today()

    # ------------------- ATTENDANCE -------------------
    PERIODS = range(1, 8)
    attendance_records = Attendance.objects.filter(student=student, date=selected_date_obj)

    attendance_display = []
    for p in PERIODS:
        record = attendance_records.filter(period=str(p)).first()
        if record:
            attendance_display.append(record)
        else:
            attendance_display.append(Attendance(
                student=student,
                date=selected_date_obj,
                period=str(p),
                status="Absent"
            ))

    total_present = sum(1 for r in attendance_display if r.status == "Present")
    total_absent = sum(1 for r in attendance_display if r.status == "Absent")
    total_periods = len(attendance_display)
    attendance_percentage = round((total_present / total_periods) * 100) if total_periods else 0

    # ------------------- DAILY % -------------------
    daily_percentage = attendance_percentage

    # ------------------- WEEKLY ATTENDANCE -------------------
    start_week = selected_date_obj - timedelta(days=selected_date_obj.weekday())
    end_week = start_week + timedelta(days=6)

    week_records = Attendance.objects.filter(
        student=student,
        date__range=[start_week, end_week]
    )

    week_present = week_records.filter(status="Present").count()
    week_total = week_records.count()

    weekly_percentage = round((week_present / week_total) * 100) if week_total else 0

    # ------------------- MONTHLY ATTENDANCE -------------------
    month_records = Attendance.objects.filter(
        student=student,
        date__year=selected_date_obj.year,
        date__month=selected_date_obj.month
    )

    month_present = month_records.filter(status="Present").count()
    month_total = month_records.count()

    monthly_percentage = round((month_present / month_total) * 100) if month_total else 0

    # ------------------- MONTHLY RECORDS -------------------
    monthly_records = Attendance.objects.filter(
        student=student,
        date__year=selected_date_obj.year,
        date__month=selected_date_obj.month
    ).order_by('-date', '-period')

    # ------------------- OD SECTION -------------------
    od_requests = ODRequest.objects.filter(student=student).order_by('-applied_on')

    # ------------------- MARKSHEET SECTION -------------------
    marksheets = Marksheet.objects.filter(student=student).order_by("-uploaded_at")

    # ------------------- EVENTS SECTION -------------------
    events = Event.objects.all().order_by('-event_datetime')

    now = timezone.now()
    for e in events:
        e.event_over = now > e.event_datetime

    joined_event_ids = Participation.objects.filter(student=student).values_list(
        "event_id", flat=True
    )

    context = {
        "student": student,
        "records": attendance_display,
        "all_records": monthly_records,
        "total_present": total_present,
        "total_absent": total_absent,
        "attendance_percentage": attendance_percentage,
        "selected_date": selected_date_obj,

        # Daily / Weekly / Monthly %
        "daily_percentage": daily_percentage,
        "weekly_percentage": weekly_percentage,
        "monthly_percentage": monthly_percentage,

        # OD & MARKS
        "od_requests": od_requests,
        "marksheets": marksheets,
        "periods": PERIODS,

        # EVENTS
        "events": events,
        "joined_event_ids": joined_event_ids,
    }

    return render(request, "students/student_dashboard.html", context)




from django.shortcuts import render, redirect
from django.contrib import messages
from .models import ODRequest, Student


from django.shortcuts import redirect

@login_required
def apply_od(request):
    if request.method == "POST":
        student = request.user.student
        date = request.POST.get("date")
        period = request.POST.get("period")
        reason = request.POST.get("reason")

        ODRequest.objects.create(
            student=student,
            date=date,
            period=period,
            reason=reason,
            status="Pending"
        )

        return redirect("student_dashboard")  



from django.contrib.auth import logout
from django.shortcuts import redirect

def student_logout(request):
    logout(request)
    return redirect('/')




@login_required
def view_marksheets(request):
    try:
        student = Student.objects.get(user=request.user)
    except Student.DoesNotExist:
        messages.error(request, "Student record not found.")
        return redirect("student_dashboard")

    marksheets = Marksheet.objects.filter(student=student).order_by("-uploaded_on")

    return render(request, "students/view_marksheets.html", {
        "marksheets": marksheets
    })
















    

from django.shortcuts import render
from django.http import JsonResponse
# import random
# import json
import numpy as np
# from nltk.tokenize import word_tokenize
# from nltk.stem import WordNetLemmatizer
#from .models import Response, models
from Chatbot.processor import chatbot_response
# Remove the comments to download additional nltk packages
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

@require_POST
@csrf_exempt
def chatbot_response_view(request):
    if request.method == 'POST':
        the_question = request.POST.get('question', '')

        response = chatbot_response(the_question)
        print(response)

        return JsonResponse({"response": response})
    else:
        
        return JsonResponse({"message": "This endpoint only accepts POST requests."})
 






























from django.utils.dateparse import parse_datetime
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages

from .models import Event, Participation
from App.models import Student


# ----------------------------------------------------
# CREATE EVENT
# ----------------------------------------------------
from django.shortcuts import render, redirect
from django.utils.dateparse import parse_datetime
from .models import Event, Competition

def create_event(request):
    if request.method == "POST":
        # Get basic event details
        title = request.POST.get("title")
        description = request.POST.get("description")
        event_datetime_input = request.POST.get("event_datetime")
        event_datetime = parse_datetime(event_datetime_input)

        # Create the event
        event = Event.objects.create(
            title=title,
            description=description,
            event_datetime=event_datetime
        )

        # -----------------------------
        # Create competitions (optional)
        # -----------------------------
        count = int(request.POST.get("count", 0))  # number of competitions
        for i in range(1, count + 1):
            comp_name = request.POST.get(f"competition_{i}")
            if comp_name:
                Competition.objects.create(event=event, name=comp_name)

        # Redirect to event list
        return redirect("event-list")

    return render(request, "app/create_event.html")


# ----------------------------------------------------
# SHOW ALL EVENTS
# ----------------------------------------------------
def event_list(request):
    events = Event.objects.all().order_by('-event_datetime')
    return render(request, "app/event_list.html", {"events": events})


from django.shortcuts import render, get_object_or_404, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from App.models import Event, Participation, Student






from django.shortcuts import render, get_object_or_404, redirect
from django.contrib import messages

def delete_event(request, event_id):
    event = get_object_or_404(Event, id=event_id)
    event.delete()

    return redirect("event-list")







from django.shortcuts import render, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.utils import timezone
from .models import Event, Participation, Student
from django.shortcuts import render, get_object_or_404, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.utils import timezone
from .models import Event, Student, Participation
from django.shortcuts import render, get_object_or_404, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.utils import timezone
from .models import Event, Student, Participation
@login_required
def event_detail(request, event_id):
    event = get_object_or_404(Event, id=event_id)
    student = None
    already_joined = False
    student_competition = None

    # Check if student exists
    if request.user.is_authenticated:
        try:
            student = Student.objects.get(user=request.user)
        except Student.DoesNotExist:
            student = None

    # Calculate event over or not
    now = timezone.now()
    event_over = now > event.event_datetime

    # STOP joining if event time passed
    if request.method == "POST" and student:
        if event_over:
            messages.error(request, "Event time is over. You cannot join now.")
            return redirect("event-detail", event_id=event.id)

        selected_competition_id = request.POST.get("competition_id")
        participation, created = Participation.objects.get_or_create(
            event=event, student=student
        )

        if not created:
            messages.warning(request, "You already joined this event!")
        else:
            if selected_competition_id:
                participation.competition_id = selected_competition_id
                participation.save()
            messages.success(request, "You successfully joined the event!")

        return redirect("event-detail", event_id=event.id)

    # Participants list
    participants = Participation.objects.filter(event=event).order_by("timestamp")

    if student:
        participation = participants.filter(student=student).first()
        already_joined = participation is not None
        if already_joined and participation.competition:
            student_competition = participation.competition

    # Countdown time
    time_remaining = max((event.event_datetime - now).total_seconds(), 0)

    context = {
        "event": event,
        "student": student,
        "already_joined": already_joined,
        "student_competition": student_competition,
        "participants": participants,
        "time_remaining": int(time_remaining),
        "event_over": event_over,  # <-- ADD THIS
    }
    return render(request, "app/event_detail.html", context)





from django.shortcuts import render, get_object_or_404, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from App.models import Event, Participation, Student



def Student_event_detail(request, event_id):
    event = get_object_or_404(Event, id=event_id)

    # All participants for this event, ordered by join time
    participants = Participation.objects.filter(event=event).order_by('timestamp')

    student = None
    already_joined = False

    try:
        student = Student.objects.get(user=request.user)
        already_joined = participants.filter(student=student).exists()
    except Student.DoesNotExist:
        student = None

    context = {
        "event": event,
        "student": student,
        "already_joined": already_joined,
        "participants": participants,
    }

    return render(request, "students/student_event_detail.html", context)






from django.shortcuts import render, get_object_or_404, redirect
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from .models import Event, Student, Participation
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.contrib.auth.decorators import login_required

@login_required
def join_event(request, event_id):
    student = Student.objects.get(user=request.user)
    event = get_object_or_404(Event, id=event_id)

    if request.method == "POST":
        selected_competition_id = request.POST.get("competition_id")

        # Create or get participation
        participation, created = Participation.objects.get_or_create(
            event=event,
            student=student
        )

        if not created:
            return JsonResponse({"status": "warning", "message": "You already joined this event!"})

        # Save competition correctly
        if selected_competition_id:
            participation.competition_id = selected_competition_id
            participation.save()

        return redirect(request,"students/student_dashboard.html")

    return redirect("event-detail", event_id=event.id)







import csv
from django.http import HttpResponse
from .models import Event, Participation

def download_event_participants(request, event_id):
    try:
        event = Event.objects.get(id=event_id)
    except Event.DoesNotExist:
        return HttpResponse("Event not found", status=404)

    participants = Participation.objects.filter(event=event)

    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = f'attachment; filename="event_{event_id}_participants.csv"'

    writer = csv.writer(response)

    writer.writerow(["Student ID", "Student Name", "Competition", "Joined Date"])

    for p in participants:
        competition_name = p.competition.name if p.competition else "Not Selected"

        writer.writerow([
            p.student.student_id,
            p.student.name,
            competition_name,
            p.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        ])

    return response






# ----------------------------------------------------
# SHOW PARTICIPATED STUDENTS TO TEACHER
# ----------------------------------------------------
@login_required
def participation_list(request, event_id):
    event = get_object_or_404(Event, id=event_id)
    participants = Participation.objects.filter(event=event)

    return render(request, "students/participation_list.html", {
        "event": event,
        "participants": participants,
    })