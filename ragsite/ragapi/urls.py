from django.urls import path
from .views import UploadPDF , QuestionAnswer

urlpatterns = [
    path('upload/', UploadPDF.as_view(), name='upload_pdf'),
    path('ask/', QuestionAnswer.as_view(), name='ask_question'),
]
