from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static

from .views import home, index, RegisterView, logout_view,upload_marksheet,view_marksheets,download_attendance
from . import views

urlpatterns = [
    path('', home, name='users-home'),
    path('profile/', views.home, name='users-home'),
    path('register/', RegisterView.as_view(), name='users-register'),
    path('profile1/', views.profile, name='users-profile'),
    path('logout_view/', logout_view, name='logout_view'),
    path('video_stream/', views.video_stream, name='video_stream'),
    path('add_photos/', views.add_photos, name='add_photos'),
    path('add_photos/<slug:emp_id>/', views.click_photos, name='click_photos'),

    path('train_model/', views.train_model, name='train_model'),
    path('train_status/', views.train_status, name='train_status'),
    path('stop_training/', views.stop_training, name='stop_training'),

    path('detected/', views.detected, name='detected'),
    path('select-period/', views.select_period, name='select_period'),
    path('identify/', views.identify, name='identify'),

    path('add_emp/', views.add_emp, name='add_emp'),
    path('database/', views.database, name='database'),
    path('test3/', views.test3, name='test3'),

    path('attendance/', views.attendance_history, name='attendance_history'),
    path("attendance/download/", download_attendance, name="download-attendance"),


    path('student/login/', views.student_login, name="student-login"),
   
    path("logout/", views.student_logout, name="student_logout"),
    path('student/dashboard/', views.student_dashboard, name='student_dashboard'),
    path('apply-od/', views.apply_od, name='apply_od'),
    path("upload-marksheet/", upload_marksheet, name="upload_marksheet"),
    path("student/view-marksheets/", view_marksheets, name="view_marksheets"),



 

    
    path('teacher/od-requests/', views.teacher_od_requests, name='teacher-od-requests'),
    path('chatbot/', views.chatbot_response_view,name='chatbot'),




    path("events/", views.event_list, name="event-list"),
    path("events/<int:event_id>/delete/", views.delete_event, name="event-delete"),
    path("events/create/", views.create_event, name="create-event"),
    path("events/<int:event_id>/", views.event_detail, name="event-detail"),
    path("student_events/<int:event_id>/", views.Student_event_detail, name="student-event-detail"),
    path("events/<int:event_id>/join/", views.join_event, name="join-event"),
    path("events/<int:event_id>/participants/", views.participation_list, name="participation-list"),
    path("download_event/<int:event_id>/", views.download_event_participants, name="download-event"),


    







  

]

# Add this to serve media files during development
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
