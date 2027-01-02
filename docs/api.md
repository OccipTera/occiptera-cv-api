# OccipLab API (v1)

> Generated from the running app by `python -m occiplab_api.export_api_docs`. Do not edit by hand.
> The machine-readable contract is [`openapi.v1.json`](openapi.v1.json); in a running
> development server the interactive reference is at `/docs`.

## Conventions

- **Base path** `/api/v1`. JSON is camelCase. Timestamps are ISO 8601 UTC.
- **Errors** are `application/problem+json` (RFC 9457) with a stable `code` and a `traceId`.
- **Auth** is a bearer access token in the `Authorization` header, never in the URL. Someone
  else's resource and a missing one both return `404`.
- **Starting work** returns `202` with a `Location` for the run. Retrying with the same
  `Idempotency-Key` returns the run already started; reusing a key with a different body is `422`.
- **Changing a job** needs `If-Match` with the `ETag` from the last read (`428` when missing,
  `412` when stale).
- **Lists** return `nextCursor`; pass it back as `cursor` to continue.
- **Limits**: `429` when you have too many runs or uploads in progress.


## Compute

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/compute/machines` | Your machines | `compute_listMachines` |
| PATCH | `/api/v1/compute/machines/{machine_id}` | Rename a machine or choose which workloads it may run | `compute_updateMachine` |
| DELETE | `/api/v1/compute/machines/{machine_id}` | Remove a machine | `compute_removeMachine` |
| POST | `/api/v1/compute/pairing-codes` | Create a pairing code for a machine | `compute_createPairingCode` |
| GET | `/api/v1/compute/targets` | Where a workload can run, and why a machine cannot | `compute_targets` |
| GET | `/api/v1/compute/workloads` | The workloads a machine may run | `compute_workloads` |

## Dataset

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/jobs/{job_id}/dataset` | What the job's dataset contains | `dataset_get` |
| GET | `/api/v1/jobs/{job_id}/dataset/files` | List one folder of the dataset | `dataset_listFiles` |
| GET | `/api/v1/jobs/{job_id}/dataset/files/content` | Read one small dataset file (image, text, JSON or XML) | `dataset_getFile` |
| DELETE | `/api/v1/jobs/{job_id}/video` | Remove the job's video | `video_delete` |

## Dataset outputs

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/jobs/{job_id}/exports/{export_id}/download` | Download a finished export | `exports_download` |
| POST | `/api/v1/jobs/{job_id}/versions/{version_id}/exports` | Export a version as a zip | `exports_start` |
| GET | `/api/v1/jobs/{job_id}/versions/{version_id}/outputs` | Everything made from a version, newest first | `outputs_list` |
| GET | `/api/v1/models` | Every trained model of your datasets | `models_library` |

## Dataset versions

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/jobs/{job_id}/publish-check` | What stops this job's dataset from being published | `versions_publishCheck` |
| GET | `/api/v1/jobs/{job_id}/versions` | List a job's versions, newest first | `versions_list` |
| POST | `/api/v1/jobs/{job_id}/versions` | Publish the draft as a new version | `versions_publish` |
| GET | `/api/v1/jobs/{job_id}/versions/{version_id}` | Get a version | `versions_get` |
| DELETE | `/api/v1/jobs/{job_id}/versions/{version_id}` | Delete a version | `versions_delete` |

## Datasets

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/datasets` | Your datasets, newest first | `datasets_list` |
| GET | `/api/v1/datasets/{dataset_id}` | Get a dataset | `datasets_get` |
| PATCH | `/api/v1/datasets/{dataset_id}` | Rename a dataset | `datasets_rename` |
| GET | `/api/v1/datasets/{dataset_id}/exports/{export_id}/download` | Download a finished export | `datasets_downloadExport` |
| GET | `/api/v1/datasets/{dataset_id}/versions` | A dataset's versions, newest first | `datasets_versions` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}` | Get one version of a dataset | `datasets_version` |
| DELETE | `/api/v1/datasets/{dataset_id}/versions/{version_id}` | Delete a version | `datasets_deleteVersion` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}/evaluations` | The evaluations of a version, newest first | `datasets_evaluations` |
| POST | `/api/v1/datasets/{dataset_id}/versions/{version_id}/evaluations` | Evaluate a model on a version | `datasets_startEvaluation` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}/evaluations/candidates` | The models you can evaluate on a version, with their class overlap | `datasets_evaluationCandidates` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}/evaluations/{evaluation_id}` | One evaluation and, once it is completed, its result | `datasets_evaluation` |
| POST | `/api/v1/datasets/{dataset_id}/versions/{version_id}/evaluations/{evaluation_id}/cancel` | Stop an evaluation | `datasets_cancelEvaluation` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}/evaluations/{evaluation_id}/frames` | Links to the worst frames of a completed evaluation | `datasets_evaluationFrames` |
| POST | `/api/v1/datasets/{dataset_id}/versions/{version_id}/evaluations/{evaluation_id}/review-opened` | Note that a worst frame was opened in Review | `datasets_evaluationReviewOpened` |
| POST | `/api/v1/datasets/{dataset_id}/versions/{version_id}/exports` | Export a version as a zip | `datasets_startExport` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}/health` | The state of a version's health check and its report | `datasets_versionHealth` |
| POST | `/api/v1/datasets/{dataset_id}/versions/{version_id}/health` | Check a version's data for leakage, duplicates and label problems | `datasets_checkHealth` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}/images` | The images of a version with its own labels, filtered and in pages | `datasets_versionImages` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}/outputs` | Everything made from a version, newest first | `datasets_outputs` |
| GET | `/api/v1/datasets/{dataset_id}/versions/{version_id}/training-comparison` | Compare finished training runs of a version | `datasets_compareTraining` |
| POST | `/api/v1/datasets/{dataset_id}/versions/{version_id}/training-runs` | Train a model on a version | `datasets_startTraining` |
| GET | `/api/v1/models/{run_id}` | One trained model: what it was trained on and how it scored | `models_get` |
| PATCH | `/api/v1/models/{run_id}` | Rename a model (empty goes back to the default name) | `models_rename` |
| GET | `/api/v1/models/{run_id}/evaluations` | Every evaluation of one model, newest first | `models_evaluations` |

## Health

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/health/live` | Liveness probe | `health_live` |
| GET | `/health/ready` | Readiness probe | `health_ready` |

## Job runs

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/jobs/{job_id}/runs` | List every background run of the job, newest first | `jobRuns_list` |
| POST | `/api/v1/jobs/{job_id}/runs/{run_id}/retarget` | Move a waiting machine run to the cloud | `jobRuns_retarget` |

## Jobs

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/jobs` | List your jobs, most recently opened first | `jobs_list` |
| POST | `/api/v1/jobs` | Create a draft job | `jobs_create` |
| GET | `/api/v1/jobs/{job_id}` | Get a job, optionally with its workspace data | `jobs_get` |
| PATCH | `/api/v1/jobs/{job_id}` | Update a job | `jobs_update` |
| DELETE | `/api/v1/jobs/{job_id}` | Delete a job and all of its data | `jobs_delete` |
| GET | `/api/v1/jobs/{job_id}/annotations` | Get a job's classes and objects | `annotations_get` |
| PUT | `/api/v1/jobs/{job_id}/annotations` | Replace a job's classes and objects | `annotations_replace` |
| GET | `/api/v1/jobs/{job_id}/scrub` | The job's timeline preview sprite | `jobs_getScrub` |
| GET | `/api/v1/jobs/{job_id}/thumbnail` | The job's first-frame picture | `jobs_getThumbnail` |
| GET | `/api/v1/jobs/{job_id}/video` | The job's video (HTTP Range supported) | `jobs_getVideo` |
| POST | `/api/v1/jobs/{job_id}/video-ticket` | A short-lived ticket for the video route | `jobs_createVideoTicket` |
| GET | `/api/v1/jobs/{job_id}/video/frames` | The video's frame table | `jobs_getFrameTable` |

## Me

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/auth/config` | How to sign in (public) | `auth_config` |
| GET | `/api/v1/me` | The signed-in user | `me_get` |
| PATCH | `/api/v1/me` | Change your display name | `me_update` |
| GET | `/api/v1/me/activity` | Everything of yours that is running in the background | `me_activity` |
| GET | `/api/v1/me/preferences` | Your saved interface preferences | `me_preferencesGet` |
| PATCH | `/api/v1/me/preferences` | Change some of your interface preferences | `me_preferencesUpdate` |
| PUT | `/api/v1/me/recent-jobs/{job_id}` | Record that you opened a job | `me_openJob` |

## Notifications

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/me/notifications` | Your notifications, newest first | `notifications_list` |
| DELETE | `/api/v1/me/notifications` | Remove all your notifications | `notifications_clear` |
| POST | `/api/v1/me/notifications/read` | Mark notifications read | `notifications_read` |
| DELETE | `/api/v1/me/notifications/{notification_id}` | Remove one notification | `notifications_delete` |

## Quality

| Method | Path | What it does | Operation id |
|---|---|---|---|
| POST | `/api/v1/jobs/{job_id}/quality-checks` | Start the quality check | `qualityChecks_start` |
| GET | `/api/v1/jobs/{job_id}/quality-checks/{check_id}` | Follow a quality check | `qualityChecks_get` |
| GET | `/api/v1/jobs/{job_id}/quality-issues` | List the flagged frames | `qualityIssues_list` |
| PATCH | `/api/v1/jobs/{job_id}/quality-issues` | Accept, ignore, mark not visible, restore or reset flagged frames | `qualityIssues_update` |

## Re-anchors

| Method | Path | What it does | Operation id |
|---|---|---|---|
| POST | `/api/v1/jobs/{job_id}/reanchors` | Re-anchor objects from a frame onward | `reanchors_start` |
| GET | `/api/v1/jobs/{job_id}/reanchors/{operation_id}` | Get a re-anchor operation | `reanchors_get` |

## Realtime

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/jobs/{job_id}/events` | Live events for one job (SSE) | `events_stream` |
| GET | `/api/v1/jobs/{job_id}/logs` | History of a job's events | `logs_list` |
| GET | `/api/v1/me/job-updates` | Live card updates for my jobs (SSE) | `jobUpdates_stream` |

## Review

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/jobs/{job_id}/review/frames` | A range of frames: each one's boxes, the reviewer's edits and a link to its image | `review_getFrames` |
| GET | `/api/v1/jobs/{job_id}/review/frames/{frame_index}` | One frame's boxes, the reviewer's edits and a link to its image | `review_getFrame` |
| GET | `/api/v1/jobs/{job_id}/review/overrides` | Every edit the reviewer has made, by frame | `review_getOverrides` |
| PUT | `/api/v1/jobs/{job_id}/review/overrides` | Save the reviewer's box edits | `review_saveOverrides` |

## Runs

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/runs` | Every background run of yours, active first, then newest | `runs_list` |

## Tracking runs

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/jobs/{job_id}/tracking-runs` | List a job's tracking runs, newest first | `trackingRuns_list` |
| POST | `/api/v1/jobs/{job_id}/tracking-runs` | Start tracking | `trackingRuns_start` |
| GET | `/api/v1/jobs/{job_id}/tracking-runs/preview` | What a tracking run would track, and what it would drop | `trackingRuns_preview` |
| GET | `/api/v1/jobs/{job_id}/tracking-runs/{run_id}` | Get a tracking run | `trackingRuns_get` |
| POST | `/api/v1/jobs/{job_id}/tracking-runs/{run_id}/cancel` | Cancel a tracking run | `trackingRuns_cancel` |

## Training runs

| Method | Path | What it does | Operation id |
|---|---|---|---|
| GET | `/api/v1/catalog/tracking-models` | Models available for tracking | `catalog_trackingModels` |
| GET | `/api/v1/catalog/training-contract` | The training settings, presets, metrics, charts and result documents | `catalog_trainingContract` |
| GET | `/api/v1/catalog/training-models` | Base models available for training | `catalog_trainingModels` |
| POST | `/api/v1/jobs/{job_id}/training-runs` | Start training on a job's dataset | `trainingRuns_start` |
| GET | `/api/v1/training-runs` | List your training runs, newest first | `trainingRuns_list` |
| GET | `/api/v1/training-runs/{run_id}` | Get a training run | `trainingRuns_get` |
| GET | `/api/v1/training-runs/{run_id}/artifacts/model` | Download the trained weights | `trainingRuns_model` |
| GET | `/api/v1/training-runs/{run_id}/artifacts/predictions` | Links to the run's sample prediction images | `trainingRuns_predictions` |
| POST | `/api/v1/training-runs/{run_id}/cancel` | Cancel a training run | `trainingRuns_cancel` |
| GET | `/api/v1/training-runs/{run_id}/exports` | The exports of a completed run and the formats it can be exported to | `trainingRuns_exports` |
| POST | `/api/v1/training-runs/{run_id}/exports` | Export a completed run's model to another format | `trainingRuns_startExport` |
| GET | `/api/v1/training-runs/{run_id}/exports/{export_id}/download` | Download a completed export | `trainingRuns_exportDownload` |
| GET | `/api/v1/training-runs/{run_id}/package` | The model package of a completed run | `trainingRuns_package` |
| GET | `/api/v1/training-runs/{run_id}/package/files/{name}` | Download model.json or a licence file of a run's package | `trainingRuns_packageFile` |
| GET | `/api/v1/training-runs/{run_id}/predictions` | Whether a model can be tried, and its earlier results | `trainingRuns_listPredictions` |
| POST | `/api/v1/training-runs/{run_id}/predictions` | Run a model on the video of one of your jobs | `trainingRuns_startPrediction` |
| POST | `/api/v1/training-runs/{run_id}/predictions/image` | Run a model on an image | `trainingRuns_startImagePrediction` |
| GET | `/api/v1/training-runs/{run_id}/predictions/{prediction_id}` | One try-out of a model: its state (the poll) | `trainingRuns_prediction` |
| DELETE | `/api/v1/training-runs/{run_id}/predictions/{prediction_id}` | Stop a try-out if it is running, and remove it and its result | `trainingRuns_deletePrediction` |
| GET | `/api/v1/training-runs/{run_id}/predictions/{prediction_id}/document` | The result of a completed try-out | `trainingRuns_predictionDocument` |
| GET | `/api/v1/training-runs/{run_id}/predictions/{prediction_id}/download` | The detections at or above a confidence, as COCO JSON or YOLO labels | `trainingRuns_predictionDownload` |
| GET | `/api/v1/training-runs/{run_id}/predictions/{prediction_id}/picture` | A short-lived link to the picture of an image run | `trainingRuns_predictionPicture` |
| POST | `/api/v1/training-runs/{run_id}/publish` | Publish a finished training run's model (a visibility rule only: the owner's weights and package downloads are not gated by it) | `trainingRuns_publish` |

## Video uploads

| Method | Path | What it does | Operation id |
|---|---|---|---|
| POST | `/api/v1/jobs/{job_id}/video-uploads` | Start (or resume) a video upload | `videoUploads_create` |
| GET | `/api/v1/jobs/{job_id}/video-uploads/{upload_id}` | Status of an upload | `videoUploads_get` |
| DELETE | `/api/v1/jobs/{job_id}/video-uploads/{upload_id}` | Cancel an upload | `videoUploads_cancel` |
| PUT | `/api/v1/jobs/{job_id}/video-uploads/{upload_id}/blocks/{index}` | Store one block of the upload | `videoUploads_putBlock` |
| POST | `/api/v1/jobs/{job_id}/video-uploads/{upload_id}/complete` | Finish an upload and queue its check | `videoUploads_complete` |
| POST | `/api/v1/jobs/{job_id}/video-uploads/{upload_id}/sas` | Renew the upload (its expiry and limits) | `videoUploads_renew` |

## Error codes

Every error body has a `code` you can switch on. Codes not listed here are `http.<status>`
(for example `http.404`), and `request.validation_failed` lists the offending fields in `errors`.

| Code | HTTP | Meaning |
|---|---|---|
| `compute.device_busy` | 409 | The device is busy; try another or wait. |
| `compute.device_disabled` | 409 | The device was turned off on the machine. |
| `compute.device_not_found` | 404 | The device does not exist on that machine. |
| `compute.device_too_small` | 422 | The device does not have the memory this workload needs. |
| `compute.machine_not_found` | 404 | The machine does not exist or is not yours. |
| `compute.no_machines` | 409 | You have no machine paired yet. |
| `compute.retarget_conflict` | 409 | The run was picked up on the machine before it could move. |
| `compute.target_not_allowed` | 422 | This kind of run cannot go to that place. |
| `connector.not_found` | 404 | The machine does not exist. |
| `connector.pairing_code_invalid` | 400 | The pairing code is wrong, used or expired. |
| `connector.revoked` | 401 | This machine was removed; pair it again. |
| `connector.update_required` | 426 | Update the connector. |
| `dataset.file_not_found` | 404 | That dataset file does not exist. |
| `dataset.folder_not_found` | 404 | That dataset folder does not exist. |
| `dataset.not_found` | 404 | The dataset does not exist or is not yours. |
| `dataset.too_large` | 413 | The dataset is larger than the API may open (staging byte or file cap). |
| `dispatch.unavailable` | 503 | Work queues are not configured. |
| `evaluation.not_found` | 404 | The evaluation does not exist for this version or is not yours. |
| `evaluation.unsupported` | 409 | This model cannot be evaluated yet. |
| `export.not_found` | 404 | The export does not exist for this run or is not yours. |
| `export.unsupported` | 409 | This model family cannot be exported to that format. |
| `file.too_large` | 413 | The file is too large to preview. |
| `file.unsupported_type` | 415 | That kind of file cannot be previewed. |
| `job.bad_name` | 422 | A job's name must be 1 to 80 characters. |
| `job.not_found` | 404 | The job does not exist or is not yours. |
| `job.running` | 409 | The job is running; stop it first. |
| `job.training_active` | 409 | A training run is still using the job. |
| `limit.reached` | 429 | You are over a rate or concurrency limit. |
| `model.not_found` | 404 | The model does not exist or is not yours. |
| `object.not_found` | 404 | An object in the request is not part of the job. |
| `precondition.failed` | 412 | The resource changed since you read it; reload and retry. |
| `precondition.required` | 428 | Send If-Match with the ETag you last read. |
| `quality.issue_not_found` | 404 | A flagged frame in the request does not exist. |
| `quality.tracking_incomplete` | 409 | The quality check needs a tracking run that finished. |
| `reanchor.machine_not_ready` | 409 | A new object can be tracked in the cloud, or on a machine with the latest tracking bundle. |
| `reanchor.no_dataset` | 404 | The job has no tracked dataset to re-anchor from. |
| `reanchor.not_found` | 404 | The re-anchor operation is unknown for this job. |
| `reanchor.object_not_found` | 404 | An object in the request is not part of the job. |
| `request.invalid_cursor` | 400 | The page cursor is not valid. |
| `request.invalid_include` | 400 | An include value is not recognised. |
| `run.already_running` | 409 | A run of this kind is already in progress. |
| `run.no_objects` | 422 | Tracking needs at least one object. |
| `run.no_video` | 422 | Tracking needs a video. |
| `run.not_found` | 404 | The run does not exist or is not yours. |
| `run.queue_failed` | 502 | The run could not be queued. |
| `storage.unavailable` | 503 | Storage is temporarily unavailable. |
| `version.bad_target` | 400 | That dataset cannot be published to. |
| `version.blocked` | 409 | Something has to be fixed before this job can be published. |
| `version.in_use` | 409 | A model or another output uses this version. |
| `version.not_found` | 404 | The version does not exist for this job. |
| `video.frame_table_missing` | 404 | There is no frame table for the job's video (yet). |
| `video.not_found` | 404 | The job has no video. |
| `video.playback_not_ready` | 409 | The playback copy of this video is not ready yet. |
| `worker.artifact_scope` | 403 | The run asked for a blob outside what it may read or write. |
| `worker.run_token_invalid` | 401 | The run token is invalid, expired or the run has ended. |
| `worker.run_token_scope` | 403 | The run token does not cover this run. |
