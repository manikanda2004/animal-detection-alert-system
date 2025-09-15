import cv2
import urllib.request
import dropbox
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from datetime import datetime

from time import sleep
font = cv2.FONT_HERSHEY_SIMPLEX
class TransferData:
    def __init__(self, access_token):
        self.access_token = access_token

    def upload_file(self, file_from, file_to):
        """upload a file to Dropbox using API v2
        """
        dbx = dropbox.Dropbox(self.access_token)

        with open(file_from, 'rb') as f:
            dbx.files_upload(f.read(), file_to)

access_token = 'OudsSqZa1PgAAAAAAAAAAdeCwBUvj2J4OCpi3j14MFveumcsJt-itIziqL4ztb6J'
local_file_path = "img.jpg"
transferData = TransferData(access_token)
dropbox_destination_path=f"/uploaded_images/img_{datetime.now().strftime('%Y%m%d-%H%M%S')}.jpg" # The full path to upload the file to, including the file name
transferData.upload_file(local_file_path, dropbox_destination_path)

