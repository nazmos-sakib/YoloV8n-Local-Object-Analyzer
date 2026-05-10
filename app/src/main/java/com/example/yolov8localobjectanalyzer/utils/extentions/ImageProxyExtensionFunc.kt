package com.example.yolov8localobjectanalyzer.utils.extentions

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream
import androidx.core.graphics.createBitmap

/**
 * Extension function to convert ImageProxy
 */

fun ImageProxy.rgbToBitmap(): Bitmap {
    val buffer = planes[0].buffer
    val bitmap = createBitmap(width, height)
    bitmap.copyPixelsFromBuffer(buffer)
    return bitmap
}