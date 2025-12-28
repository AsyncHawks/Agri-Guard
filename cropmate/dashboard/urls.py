from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    path('home/', views.home_view, name='home'),
    path('sensors/', views.sensors_view, name='sensors'),
    path('weather/', views.weather_view, name='weather'),
    path('prediction/', views.prediction_view, name='prediction'),
    path('detection/', views.detection_view, name='detection'),
    path('login/', views.login_view, name='login'),
    path('signup/', views.signup_view, name='signup'),
    path('logout/', views.logout_view, name='logout'),
]