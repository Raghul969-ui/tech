# ICBHI dataset validation

Measured on 25 December 2026 from the files under `data/icbhi/`.

## Acquisition and integrity

The [official archive](https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip) was saved as `data/ICBHI_final_database.zip`. Its length of 1,978,998,275 bytes matches the size listed by [DataCite for the Harvard copy](https://api.datacite.org/dois/10.7910/DVN/HT6PKI). Harvard's download endpoint redirected to a status page that returned HTTP 403.

The official server presented a certificate that expired in November 2022. For this download only, the client checked the exact observed certificate SHA-256 before requesting data. Normal TLS verification was unavailable. No system trust settings changed. There was no independent publisher checksum to authenticate these bytes. The following locally calculated fingerprints support repeatability.

| Item | SHA-256 |
| --- | --- |
| ZIP | `e34e9913c43ee9da62af4faa7335d8eda7ce9883c315b69b07cfcbde28650e4c` |
| Imported WAV/TXT paths and content including metadata | `3ce44992aae0914f9febeb9b166e0d4055a0c35ac2225795963b31278f8f1486` |

All 1,844 archive members passed ZIP CRC validation. The expanded size was 2,180,891,515 bytes. The archive includes 920 WAVs, 920 paired annotations, two text guides, a directory and a shell script. No archive script was executed. Each recording decoded in full. There were zero missing pairs, orphan annotations, duplicate WAV names, byte-identical WAVs or invalid recordings.

## Observed corpus

| Measure | Result |
| --- | ---: |
| Patients | 126 |
| Recordings with annotations | 920 |
| Duration in hours | 5.492508 |
| Original rate 44,100 Hz | 824 |
| Original rate 10,000 Hz | 6 |
| Original rate 4,000 Hz | 90 |
| Annotated cycles | 6,898 |

| Cycle label | Published train | Published test | Total |
| --- | ---: | ---: | ---: |
| Normal | 2,063 | 1,579 | 3,642 |
| Crackles | 1,215 | 649 | 1,864 |
| Wheeze | 501 | 385 | 886 |
| Both | 363 | 143 | 506 |
| All | 4,142 | 2,756 | 6,898 |

## Metadata reconciliation

The [challenge site](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge) supplied [diagnoses](https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_Challenge_diagnosis.txt) and the [official split](https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_challenge_train_test.txt). The original files are in `data/icbhi/metadata/`. All 126 patients have diagnoses. Counts are COPD 64, Healthy 26, URTI 14, Bronchiectasis 7, Pneumonia 6, Bronchiolitis 6, LRTI 2 and Asthma 1. These fields are excluded from the predictors.

The official list matches 919 stems exactly. One unique session, location and mode under patient 226 has Meditron in the list and LittC2SE on disk. The importer joins that single published train entry to the existing WAV without renaming or changing any file.

The 539 train and 381 test recordings include 79 and 49 distinct patients respectively. Two patients appear on both lists. The respiratory run kept all 49 test patients held out, moving 117 additional cycles to evaluation. The resulting test set differs from the published benchmark. The original assignments remain in the feature CSV and manifest.

## Evidence

`artifacts/dataset_manifest.json` contains recording IDs, source paths, duration, rate, diagnosis, split and cycle boundaries. `artifacts/signals/` has 920 NumPy archives with sampled waveform, filtered waveform, FFT, STFT, Mel and MFCC display arrays. The feature exporter uses the full cycles, including all three annotations shorter than 250 ms.

The source publication is Rocha et al. (2019), [An open access database for the evaluation of respiratory sound classification algorithms](https://doi.org/10.1088/1361-6579/ab03ea).
