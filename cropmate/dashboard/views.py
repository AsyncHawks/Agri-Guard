from django.shortcuts import render, redirect
from django.contrib.auth import login, authenticate, logout
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from .forms import SignupForm, LoginForm
from .ml_models import crop_recommender, plant_disease_detector

def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard:home')
        
    if request.method == 'POST':
        form = LoginForm(request.POST)
        if form.is_valid():
            email = form.cleaned_data.get('email')
            password = form.cleaned_data.get('password')
            
            try:
                user_obj = User.objects.get(email=email)
                user = authenticate(username=user_obj.username, password=password)
                if user is not None:
                    login(request, user)
                    return redirect('dashboard:home')
                else:
                    form.add_error(None, "Invalid email or password.")
            except User.DoesNotExist:
                form.add_error(None, "Invalid email or password.")
    else:
        form = LoginForm()
    return render(request, 'dashboard/login.html', {'form': form})

def signup_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard:home')

    if request.method == 'POST':
        form = SignupForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('dashboard:home')
    else:
        form = SignupForm()
    return render(request, 'dashboard/signup.html', {'form': form})

def logout_view(request):
    logout(request)
    return redirect('dashboard:login')

@login_required
def home_view(request):
    return render(request, 'dashboard/home.html')

@login_required
def sensors_view(request):
    return render(request, 'dashboard/sensors.html')

@login_required
def weather_view(request):
    return render(request, 'dashboard/weather.html')

@login_required
def prediction_view(request):
    context = {}
    if request.method == 'POST':
        try:
            n = float(request.POST.get('nitrogen'))
            p = float(request.POST.get('phosphorus'))
            k = float(request.POST.get('potassium'))
            temp = float(request.POST.get('temperature'))
            humidity = float(request.POST.get('humidity'))
            ph = float(request.POST.get('ph'))
            rainfall = float(request.POST.get('rainfall'))
            
            prediction = crop_recommender.predict(n, p, k, temp, humidity, ph, rainfall)
            context['prediction'] = prediction
            context['inputs'] = {
                'nitrogen': n, 'phosphorus': p, 'potassium': k,
                'temperature': temp, 'humidity': humidity, 'ph': ph, 'rainfall': rainfall
            }
        except Exception as e:
            context['error'] = f"Error processing prediction: {str(e)}"
            
    return render(request, 'dashboard/prediction.html', context)


@login_required
def detection_view(request):
    context = {}
    if request.method == 'POST':
        if 'image' not in request.FILES:
            context['error'] = "No image file uploaded."
        else:
            image_file = request.FILES['image']
            result = plant_disease_detector.predict_image(image_file)
            
            if 'error' in result:
                context['error'] = result['error']
            else:
                # Convert confidence to percentage
                result['confidence_percent'] = int(result['confidence'] * 100)
                context['result'] = result
            
    return render(request, 'dashboard/detection.html', context)
