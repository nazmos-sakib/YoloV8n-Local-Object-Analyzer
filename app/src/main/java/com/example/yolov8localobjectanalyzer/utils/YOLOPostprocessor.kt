package com.example.yolov8localobjectanalyzer.utils

// utils/YOLOPostprocessor.kt

import android.graphics.RectF
import android.util.Log
import com.example.yolov8localobjectanalyzer.domain.model.DetectedObject
import com.example.yolov8localobjectanalyzer.domain.model.LetterboxResult
import com.example.yolov8localobjectanalyzer.utils.Constants.ModelOutpuDebugTag
import com.example.yolov8localobjectanalyzer.utils.extentions.mapFromModel
import kotlin.math.exp

object YOLOPostprocessor {

    /**
     * Parse YOLOv8 output and extract detected objects
     *
     * YOLOv8 output shape: [1, 84, 8400]
     * Where:
     * - 84 = 4 (bbox coordinates) + 80 (class probabilities)
     * - 8400 = number of predictions (for 640x640 input)
     */
    fun parseOutputShape84x8400(
        outputArray: Array<Array<FloatArray>>,
        imageWidth: Int,
        imageHeight: Int,
        modelInputSize: Int
    ): List<DetectedObject> {
        val detections = mutableListOf<DetectedObject>()

        // Output shape: [1, 84, 8400]
        val predictions = outputArray[0]
        val numPredictions = predictions[0].size // 8400
        val numClasses = predictions.size - 4 // 80

        for (i in 0 until numPredictions) {
            // Get bounding box coordinates (center x, center y, width, height)
            val cx = predictions[0][i]
            val cy = predictions[1][i]
            val w = predictions[2][i]
            val h = predictions[3][i]

            // Convert from center coordinates to top-left coordinates
            // Scale from model input size to actual image size
            val scaleX = imageWidth.toFloat() / modelInputSize
            val scaleY = imageHeight.toFloat() / modelInputSize

            var x1 = (cx - w / 2) * scaleX
            var y1 = (cy - h / 2) * scaleY
            var x2 = (cx + w / 2) * scaleX
            var y2 = (cy + h / 2) * scaleY

            // Clamp to image boundaries
            x1 = x1.coerceIn(0f, imageWidth.toFloat())
            y1 = y1.coerceIn(0f, imageHeight.toFloat())
            x2 = x2.coerceIn(0f, imageWidth.toFloat())
            y2 = y2.coerceIn(0f, imageHeight.toFloat())

            // Get class probabilities
            var maxConf = 0f
            var maxClassId = 0

            for (j in 0 until numClasses) {
                val confidence = predictions[4 + j][i]
                if (confidence > maxConf) {
                    maxConf = confidence
                    maxClassId = j
                }
            }

            // Apply confidence threshold
            if (maxConf >= Constants.CONFIDENCE_THRESHOLD) {
                val boundingBox = RectF(x1, y1, x2, y2)
                val label = if (maxClassId < Constants.COCO_CLASSES.size) {
                    Constants.COCO_CLASSES[maxClassId]
                } else {
                    "unknown"
                }

                detections.add(
                    DetectedObject(
                        boundingBox = boundingBox,
                        label = label,
                        confidence = maxConf,
                        classId = maxClassId
                    )
                )
            }
        }

        // Apply Non-Maximum Suppression (NMS)
        return nonMaximumSuppression(detections, Constants.NMS_THRESHOLD)
    }

    /**
     * Parse YOLOv8 output for [1, 300, 6] format
     * Format: [batch, detections, (x1, y1, x2, y2, confidence, class_id)]
     */
    fun parseOutputShape300x6(
        outputArray: Array<Array<FloatArray>>,
        letterBox: LetterboxResult
    ): List<DetectedObject> {
        val detections = mutableListOf<DetectedObject>()

        // Output shape: [1, 300, 6]
        val batchOutput = outputArray[0] // First batch
        val numDetections = batchOutput.size // Should be 300
        //Log.d(ModelOutpuDebugTag, "YoloPostProcess:parseOutputShape300x6: batchOutput: ${batchOutput.size}")

        for (i in 0 until numDetections) {
            val detection = batchOutput[i]

            // Format: [x1, y1, x2, y2, confidence, class_id]
            val x1 = detection[0]
            val y1 = detection[1]
            val x2 = detection[2]
            val y2 = detection[3]
            val confidence = detection[4]
            val classId = detection[5].toInt()

            // Skip invalid or low confidence detections
            if (confidence < Constants.CONFIDENCE_THRESHOLD || x1 == 0f && y1 == 0f && x2 == 0f && y2 == 0f) {
                continue
            }

            /*
            * bounding box values between 0 and 1
            * [left=0.0237, top=0.6415, right=0.1758, bottom=0.9997]
            * These are normalized coordinates, NOT pixels.
            * Convert to pixels:
            * pixelX = normalizedX * inputWidth
            * pixelY = normalizedY * inputHeight
            * */
            val boundingBox = RectF(x1, y1, x2, y2).mapFromModel(letterBox)
            val label = if (classId < Constants.COCO_CLASSES.size) {
                Constants.COCO_CLASSES[classId]
            } else {
                "unknown"
            }

            detections.add(
                DetectedObject(
                    boundingBox = boundingBox,
                    label = label,
                    confidence = confidence,
                    classId = classId
                )
            )
        }

        // Apply Non-Maximum Suppression
        return nonMaximumSuppression(detections, Constants.NMS_THRESHOLD)
        //return detections
    }

    /**
     * Non-Maximum Suppression to remove overlapping detections
     */
    private fun nonMaximumSuppression(
        detections: List<DetectedObject>,
        iouThreshold: Float
    ): List<DetectedObject> {
        if (detections.isEmpty()) return emptyList()

        // Sort by confidence descending
        val sorted = detections.sortedByDescending { it.confidence }
        val selected = mutableListOf<DetectedObject>()

        for (current in sorted) {
            var shouldAdd = true

            for (selectedObj in selected) {
                val iou = calculateIoU(current.boundingBox, selectedObj.boundingBox)
                if (iou > iouThreshold) {
                    shouldAdd = false
                    break
                }
            }

            if (shouldAdd) {
                selected.add(current)
            }
        }

        return selected
    }

    /**
     * Calculate Intersection over Union
     */
    private fun calculateIoU(box1: RectF, box2: RectF): Float {
        val x1 = maxOf(box1.left, box2.left)
        val y1 = maxOf(box1.top, box2.top)
        val x2 = minOf(box1.right, box2.right)
        val y2 = minOf(box1.bottom, box2.bottom)

        val intersection = maxOf(0f, x2 - x1) * maxOf(0f, y2 - y1)
        val area1 = (box1.right - box1.left) * (box1.bottom - box1.top)
        val area2 = (box2.right - box2.left) * (box2.bottom - box2.top)
        val union = area1 + area2 - intersection

        return if (union > 0) intersection / union else 0f
    }
}