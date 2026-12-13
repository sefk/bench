from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render

from .loader import build_meta, load_concurrency, load_mail_quality, load_new_mac, load_options, load_rows


def index(request):
    return render(request, "bench/index.html")


def api_rows(request):
    rows = load_rows(settings.RESULTS_DIR)
    return JsonResponse({"rows": rows})


def api_new_mac(request):
    return JsonResponse(load_new_mac())


def api_options(request):
    return JsonResponse(load_options())


def api_meta(request):
    rows = load_rows(settings.RESULTS_DIR)
    return JsonResponse(build_meta(rows))


def api_concurrency(request):
    return JsonResponse({"rows": load_concurrency(settings.RESULTS_DIR)})


def api_mail_quality(request):
    return JsonResponse(load_mail_quality(settings.RESULTS_DIR))
