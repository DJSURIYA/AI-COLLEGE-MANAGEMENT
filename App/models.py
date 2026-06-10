from django.db import models
from django.contrib.auth.models import User
from datetime import date
from PIL import Image
import os

# ------from django.db import models
from django.contrib.auth.models import User
from django.db.models.signals import post_save
from django.dispatch import receiver





class Profile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE)
    phone = models.CharField(max_length=20, blank=True, null=True)
    address = models.TextField(blank=True, null=True)
    profile_image = models.ImageField(upload_to="profile_images/", default="default.jpg")

    def __str__(self):
        return f"{self.user.username} Profile"


# Create profile only once
@receiver(post_save, sender=User)
def create_user_profile(sender, instance, created, **kwargs):
    if created:
        Profile.objects.create(user=instance)



@receiver(post_save, sender=User)
def save_user_profile(sender, instance, **kwargs):
    if hasattr(instance, 'profile'):     # <-- FIX
        instance.profile.save()









# -------------------------------------------------------
# EMPLOYEE (OLD FACE RECOGNITION SYSTEM)
# -------------------------------------------------------
class Employee(models.Model):
    id = models.CharField(primary_key=True, max_length=10)
    name = models.CharField(max_length=50)

    def __str__(self):
        return self.name

    def num_photos(self):
        try:
            DIR = f"app/facerec/dataset/{self.name}_{self.id}"
            return len(os.listdir(DIR))
        except FileNotFoundError:
            return 0

class Detected(models.Model):
    emp_id = models.ForeignKey(Employee, on_delete=models.CASCADE, null=True)
    time_stamp = models.DateTimeField()
    photo = models.ImageField(upload_to='detected')

    def __str__(self):
        return f"{self.emp_id.name} | {self.time_stamp}"

class FaceRecognitionLog(models.Model):
    name = models.CharField(max_length=100)
    date = models.DateField(auto_now_add=True)
    time = models.TimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} - {self.date} {self.time}"

# -------------------------------------------------------
# EXAM ACTIVITY (WITH AI LOGS)
# -------------------------------------------------------
class ExamActivityRecord(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    language = models.CharField(max_length=50)
    image = models.ImageField(upload_to='captured_images/')
    analysis_result = models.TextField()

    def __str__(self):
        return f"{self.timestamp} | {self.language}"

class FlaggedExamActivityRecord(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    image = models.ImageField(upload_to='captured_images/')
    question = models.TextField()
    answer = models.CharField(max_length=10)  # YES / NO

    def __str__(self):
        return f"{self.timestamp} | {self.question[:30]}... | {self.answer}"

# -------------------------------------------------------
# ADMIN USER (CUSTOM)
# -------------------------------------------------------
class AdminUser(models.Model):
    username = models.CharField(max_length=100, unique=True)
    password = models.CharField(max_length=100)
    email = models.EmailField(unique=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.username

from django.db import models
from django.contrib.auth.models import User
import os

class Student(models.Model):
    student_id = models.CharField(primary_key=True, max_length=50)
    name = models.CharField(max_length=100)
    department = models.CharField(max_length=100)
    year = models.CharField(max_length=20)
    email = models.EmailField(unique=True)   # ✅ Added Email Field
    user = models.OneToOneField(User, on_delete=models.CASCADE, null=True)

    def __str__(self):
        return self.name

    def num_photos(self):
        try:
            DIR = f"app/facerec/dataset/{self.name}_{self.student_id}"
            return len(os.listdir(DIR))
        except FileNotFoundError:
            return 0
# -------------------------------------------------------
# ATTENDANCE MODEL
# -------------------------------------------------------
class Attendance(models.Model):
    STATUS_CHOICES = (('Present', 'Present'), ('Absent', 'Absent'))
    PERIOD_CHOICES = [(str(i), f"Period {i}") for i in range(1, 8)]

    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    date = models.DateField()
    period = models.CharField(max_length=2, choices=PERIOD_CHOICES)
    time = models.TimeField(null=True, blank=True)
    status = models.CharField(max_length=10, choices=STATUS_CHOICES)
    photo = models.ImageField(upload_to="attendance_photos", null=True, blank=True)

    class Meta:
        unique_together = ('student', 'date', 'period')

    def __str__(self):
        return f"{self.student.name} - {self.date} - Period {self.period} - {self.status}"

# -------------------------------------------------------
# OD REQUEST (ON DUTY)
# -------------------------------------------------------
STATUS_CHOICES = (
    ('Pending', 'Pending'),
    ('Approved', 'Approved'),
    ('Rejected', 'Rejected'),
)

class ODRequest(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    date = models.DateField(default=date.today)
    period = models.CharField(max_length=2, choices=[(str(i), f"Period {i}") for i in range(1, 8)])
    reason = models.TextField()
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default='Pending')
    applied_on = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.student.name} - Period {self.period} - {self.status}"

# -------------------------------------------------------
# MARKSHEET FOR STUDENTS (NEW)
# -------------------------------------------------------
class Marksheet(models.Model):
    EXAM_CHOICES = (
        ("Internal", "Internal"),
        ("Mid Term", "Mid Term"),
        ("Final", "Final"),
    )

    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    marksheet_file = models.FileField(upload_to="marksheets/")
    exam_type = models.CharField(max_length=20, choices=EXAM_CHOICES)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.student.name} - {self.exam_type}"

class CompetitionType(models.Model):
    name = models.CharField(max_length=100)

    def __str__(self):
        return self.name

# Then Event
class Event(models.Model):
    title = models.CharField(max_length=200)
    description = models.TextField()
    event_datetime = models.DateTimeField()
    competition_types = models.ManyToManyField(CompetitionType, blank=True)

    def __str__(self):
        return self.title

# Then Competition
class Competition(models.Model):
    event = models.ForeignKey(Event, on_delete=models.CASCADE, related_name="competitions")
    name = models.CharField(max_length=200)

    def __str__(self):
        return f"{self.name} - {self.event.title}"


class Participation(models.Model):
    event = models.ForeignKey(Event, on_delete=models.CASCADE)
    student = models.ForeignKey(Student, on_delete=models.CASCADE)
    competition = models.ForeignKey(Competition, on_delete=models.CASCADE, null=True, blank=True)
    timestamp = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('event', 'student')  # FIXED ✔

    def __str__(self):
        return f"{self.student.name} -> {self.event.title} ({self.competition.name if self.competition else 'No Competition'})"






