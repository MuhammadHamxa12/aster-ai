from django.urls import path

from . import views, workspace

app_name = "translation"
urlpatterns = [
    path("", views.workspace, name="workspace"),
    path("api/", views.translate, name="translate"),
    path("workspace/orders/<uuid:order_id>/", views.order_record, name="order_record"),
    path("workspace/chats/", workspace.chats, name="chats"),
    path("workspace/chats/<uuid:chat_id>/", workspace.chat_detail, name="chat_detail"),
    path("workspace/chats/<uuid:chat_id>/reply/", workspace.reply, name="reply"),
    path("workspace/chats/<uuid:chat_id>/stop/", workspace.stop_reply, name="stop_reply"),
    path("workspace/chats/<uuid:chat_id>/export/", workspace.export, name="export"),
    path("workspace/projects/", workspace.projects, name="projects"),
    path("workspace/projects/<uuid:project_id>/", workspace.project_detail, name="project_detail"),
]
