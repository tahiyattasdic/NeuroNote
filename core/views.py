from django.shortcuts import render, redirect, get_object_or_404
from .models import Document
from .ai_logic import (
    extract_text_from_pdf,
    get_summary,
    get_flashcards,
    create_vector_store,
    get_answer_from_document
)

def upload_document(request):
    if request.method == 'POST':
        title = request.POST['title']
        uploaded_file = request.FILES['document']
        document = Document.objects.create(title=title, uploaded_file=uploaded_file)
        return redirect('document_detail', pk=document.pk)
    documents = Document.objects.all().order_by('-uploaded_at')
    return render(request, 'core/upload.html', {'documents': documents})

# The final, corrected document_detail function for core/views.py

def document_detail(request, pk):
    document = get_object_or_404(Document, pk=pk)
    document_text = extract_text_from_pdf(document.uploaded_file.path)
    context = {'document': document}

    if request.method == 'POST':
        action = request.POST.get('action')

        if action == 'summarize':
            summary = get_summary(document_text)
            context['summary'] = summary

        elif action == 'flashcards':
            # 1. Get the entire dictionary response from the AI
            ai_response = get_flashcards(document_text)
            
            # 2. Extract JUST THE LIST of flashcards from that dictionary
            flashcards_list = ai_response.get('flashcards', []) # .get() is a safe way to do this
            
            # 3. Pass the correct list to the template
            context['flashcards'] = flashcards_list

        elif action == 'ask_question':
            question = request.POST.get('question')
            if question:
                vector_store = create_vector_store(document_text)
                answer = get_answer_from_document(vector_store, question)
                context['answer'] = answer
                context['last_question'] = question

    return render(request, 'core/detail.html', context)