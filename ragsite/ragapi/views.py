from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser
from .models import UploadedPDF
from .rag_pipeline import process_pdf  # You will create this
from rest_framework import status
from .rag_pipeline import answer_question
class UploadPDF(APIView):
    parser_classes = [MultiPartParser]

    def post(self, request):
        pdf_file = request.FILES['file']
        pdf = UploadedPDF.objects.create(file=pdf_file)
        process_pdf(pdf.file.path)  # custom RAG logic
        return Response({"message": "PDF uploaded and processed!"})

# Create your views here.
class QuestionAnswer(APIView):
    def post(self, request):
        question = request.data.get("question")
        if not question:
            return Response({"error": "No question provided"}, status=status.HTTP_400_BAD_REQUEST)

        try:
            answer = answer_question(question)
            return Response({"answer": answer})
        except Exception as e:
            return Response({"error": str(e)}, status=500)