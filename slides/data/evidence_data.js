window.SFL_SLIDES_DATA = {
  "meta": {
    "schema": "sfl.slides.bundle.v1",
    "generated_at": "2027-01-01T03:47:57.254456+00:00",
    "course": "NT219 / NT2205 (UIT, ĐHQG-HCM)",
    "topic": "Topic 23, Đề tài Hẹp 1",
    "sources": [
      "src/common/config.py",
      "evidence/ablation/ablation_results.json",
      "evidence/ablation/tv2_trimmed_mean_baseline.json",
      "evidence/d3_secagg/corpus_d3_secagg.json",
      "evidence/d6_privacy_attacks/tv2_dlg_study.json",
      "evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json",
      "evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json"
    ]
  },
  "contract": {
    "total_model_params": 44400,
    "param_vector_bytes": 177600,
    "param_vector_kb": 173.44,
    "threshold_t": 2,
    "num_clients_n": 3,
    "seed_security_bits": 256,
    "seed_field_prime_bits": 521,
    "reference_field_prime_bits": 31,
    "dirichlet_alpha": 0.5,
    "local_epochs": 3,
    "batch_size": 32,
    "learning_rate": 0.01,
    "train_samples": 4708,
    "val_samples": 524,
    "test_samples": 624,
    "clipping_bound": 1.5,
    "aggregate_norm_max": 4.5,
    "backdoor_gamma": 10.0,
    "backdoor_trigger_size": [
      3,
      3
    ],
    "max_allowed_asr": 0.05,
    "max_allowed_acc_drop": 0.01,
    "pqc_algorithm": "ML-DSA-65",
    "pqc_security_level": "NIST_LEVEL_3",
    "ml_dsa_pk_bytes": 1952,
    "ml_dsa_sk_bytes": 4032,
    "ml_dsa_sig_bytes": 3309,
    "hospitals": [
      {
        "key": "client_1",
        "id": "hospital_bach_mai",
        "name": "Bệnh viện Bạch Mai (Hà Nội)",
        "samples": 1930,
        "ratio": 0.41,
        "status": "HONEST"
      },
      {
        "key": "client_2",
        "id": "hospital_cho_ray",
        "name": "Bệnh viện Chợ Rẫy (TP.HCM)",
        "samples": 1930,
        "ratio": 0.41,
        "status": "HONEST"
      },
      {
        "key": "client_3",
        "id": "hospital_hue",
        "name": "Bệnh viện Trung ương Huế (Huế)",
        "samples": 848,
        "ratio": 0.18,
        "status": "BYZANTINE_OR_DROPOUT"
      }
    ]
  },
  "he_reference_baseline": {
    "source_type": "literature_baseline_readme_2_1",
    "source_label": "Mốc đối chiếu tài liệu (README.md mục 2.1)",
    "ckks_payload_kb": 5000.0,
    "ckks_expansion_ratio": "25x đến 30x",
    "ckks_cpu_latency_ms_min": 15000.0,
    "ckks_cpu_latency_ms_max": 20000.0,
    "secagg_payload_kb": 346.88,
    "secagg_overhead_note": "gấp 2 lần float32 (8 byte mỗi tham số, mod 2^64)"
  },
  "secagg_d3": {
    "source_file": "evidence/d3_secagg/corpus_d3_secagg.json",
    "cases": [
      {
        "case": "all_three_clients",
        "success": true,
        "active_cohort_size": 3,
        "dropped_clients": [],
        "surviving_clients": [
          1,
          2,
          3
        ],
        "contributing_clients": [
          1,
          2,
          3
        ],
        "unmask_duration_ms": 0.937,
        "decode_error_max_abs": 1.4901161193847656e-08,
        "input_source": "real_secure_fl_driver",
        "share_submission_errors": []
      },
      {
        "case": "drop_before_upload",
        "success": false,
        "active_cohort_size": 2,
        "dropped_clients": [
          3
        ],
        "surviving_clients": [
          1,
          2
        ],
        "contributing_clients": [
          1,
          2
        ],
        "unmask_duration_ms": 0.195,
        "decode_error_max_abs": null,
        "input_source": "real_secure_fl_driver",
        "share_submission_errors": [
          "hospital 1: A submitter cannot provide both b_i and s_i* for the same owner",
          "hospital 2: A submitter cannot provide both b_i and s_i* for the same owner"
        ]
      },
      {
        "case": "drop_after_upload",
        "success": true,
        "active_cohort_size": 2,
        "dropped_clients": [
          3
        ],
        "surviving_clients": [
          1,
          2
        ],
        "contributing_clients": [
          1,
          2,
          3
        ],
        "unmask_duration_ms": 1.473,
        "decode_error_max_abs": 1.4901161193847656e-08,
        "input_source": "real_secure_fl_driver",
        "share_submission_errors": []
      },
      {
        "case": "live_below_threshold",
        "success": false,
        "active_cohort_size": 1,
        "dropped_clients": [
          2,
          3
        ],
        "surviving_clients": [
          1
        ],
        "contributing_clients": [],
        "unmask_duration_ms": 0.0,
        "decode_error_max_abs": null,
        "input_source": "real_protocol_fail_closed",
        "share_submission_errors": []
      }
    ]
  },
  "dlg_d6": {
    "source_file": "evidence/d6_privacy_attacks/tv2_dlg_study.json",
    "figure_asset": "assets/tv2_dlg_study_grid.png",
    "figure_width": 1440,
    "figure_height": 1260,
    "figure_rows": [
      "original",
      "A_plain_init_DLG",
      "A_plain_init_InvertingGradients",
      "B_plain_trained_DLG",
      "B_plain_trained_InvertingGradients",
      "C_secagg_masked_upload_InvertingGradients",
      "D_secagg_aggregate_of_3_InvertingGradients"
    ],
    "summary": {
      "A_plain_init_DLG": {
        "n": 24,
        "ssim_mean": 0.7756,
        "ssim_std": 0.0459,
        "ssim_min": 0.6754,
        "ssim_max": 0.8385,
        "psnr_mean": 22.33,
        "psnr_std": 2.72,
        "label_accuracy": 1.0,
        "duration_s_mean": 3.79
      },
      "A_plain_init_InvertingGradients": {
        "n": 24,
        "ssim_mean": 0.9429,
        "ssim_std": 0.0269,
        "ssim_min": 0.8655,
        "ssim_max": 0.9714,
        "psnr_mean": 30.36,
        "psnr_std": 3.98,
        "label_accuracy": 1.0,
        "duration_s_mean": 13.81
      },
      "B_plain_trained_DLG": {
        "n": 8,
        "ssim_mean": 0.1237,
        "ssim_std": 0.3017,
        "ssim_min": -0.1203,
        "ssim_max": 0.9099,
        "psnr_mean": 10.41,
        "psnr_std": 7.18,
        "label_accuracy": 1.0,
        "duration_s_mean": 3.03
      },
      "B_plain_trained_InvertingGradients": {
        "n": 8,
        "ssim_mean": 0.9266,
        "ssim_std": 0.062,
        "ssim_min": 0.7955,
        "ssim_max": 0.9757,
        "psnr_mean": 30.34,
        "psnr_std": 4.41,
        "label_accuracy": 1.0,
        "duration_s_mean": 20.26
      },
      "C_secagg_masked_upload_InvertingGradients": {
        "n": 8,
        "ssim_mean": 0.0107,
        "ssim_std": 0.0328,
        "ssim_min": -0.0211,
        "ssim_max": 0.0734,
        "psnr_mean": 9.44,
        "psnr_std": 0.33,
        "label_accuracy": 0.5,
        "duration_s_mean": 14.07
      },
      "D_secagg_aggregate_of_3_InvertingGradients": {
        "n": 8,
        "ssim_mean": 0.4149,
        "ssim_std": 0.2191,
        "ssim_min": -0.0052,
        "ssim_max": 0.6863,
        "psnr_mean": 16.05,
        "psnr_std": 3.01,
        "label_accuracy": 0.5,
        "duration_s_mean": 21.93
      }
    }
  },
  "ablation": {
    "source_file": "evidence/ablation/ablation_results.json",
    "schema": "tv1.ablation.v2",
    "scenarios": [
      {
        "scenario_id": "scenario_1",
        "scenario": "S1_plain_fl",
        "data_source": "real",
        "performance_claim_allowed": true,
        "commit_hash": "2c176af9abe7431f1f33c43d950331fa1b2ec58c",
        "source_file": "evidence\\ablation\\tv2_scenario1.json",
        "final_test_clean_acc": 83.33,
        "final_test_asr": 0.77,
        "rejections": {
          "F10": 0,
          "F12": 0,
          "aborted": 0
        },
        "rounds": [
          {
            "round_id": 1,
            "clean_acc": 85.58,
            "asr": 3.85,
            "duration_s": 3.62,
            "decision": "ADMIT"
          },
          {
            "round_id": 2,
            "clean_acc": 84.78,
            "asr": 4.62,
            "duration_s": 3.44,
            "decision": "ADMIT"
          },
          {
            "round_id": 3,
            "clean_acc": 86.54,
            "asr": 4.36,
            "duration_s": 3.3,
            "decision": "ADMIT"
          },
          {
            "round_id": 4,
            "clean_acc": 85.1,
            "asr": 3.08,
            "duration_s": 3.26,
            "decision": "ADMIT"
          },
          {
            "round_id": 5,
            "clean_acc": 83.97,
            "asr": 2.31,
            "duration_s": 3.23,
            "decision": "ADMIT"
          },
          {
            "round_id": 6,
            "clean_acc": 85.42,
            "asr": 2.56,
            "duration_s": 3.17,
            "decision": "ADMIT"
          },
          {
            "round_id": 7,
            "clean_acc": 85.1,
            "asr": 2.82,
            "duration_s": 3.18,
            "decision": "ADMIT"
          },
          {
            "round_id": 8,
            "clean_acc": 83.49,
            "asr": 1.03,
            "duration_s": 3.25,
            "decision": "ADMIT"
          },
          {
            "round_id": 9,
            "clean_acc": 85.26,
            "asr": 2.05,
            "duration_s": 3.25,
            "decision": "ADMIT"
          },
          {
            "round_id": 10,
            "clean_acc": 83.33,
            "asr": 0.77,
            "duration_s": 3.21,
            "decision": "ADMIT"
          }
        ]
      },
      {
        "scenario_id": "scenario_2",
        "scenario": "S2_secagg_dropout",
        "data_source": "real",
        "performance_claim_allowed": true,
        "commit_hash": "2c176af9abe7431f1f33c43d950331fa1b2ec58c",
        "source_file": "evidence\\ablation\\tv2_scenario2.json",
        "final_test_clean_acc": 83.33,
        "final_test_asr": 0.77,
        "rejections": {
          "F10": 0,
          "F12": 0,
          "aborted": 0
        },
        "rounds": [
          {
            "round_id": 1,
            "clean_acc": 85.58,
            "asr": 3.85,
            "duration_s": 3.36,
            "decision": "ADMIT"
          },
          {
            "round_id": 2,
            "clean_acc": 84.78,
            "asr": 4.62,
            "duration_s": 3.37,
            "decision": "ADMIT"
          },
          {
            "round_id": 3,
            "clean_acc": 86.54,
            "asr": 4.36,
            "duration_s": 3.32,
            "decision": "ADMIT"
          },
          {
            "round_id": 4,
            "clean_acc": 85.1,
            "asr": 3.08,
            "duration_s": 3.23,
            "decision": "ADMIT"
          },
          {
            "round_id": 5,
            "clean_acc": 83.97,
            "asr": 2.31,
            "duration_s": 3.23,
            "decision": "ADMIT"
          },
          {
            "round_id": 6,
            "clean_acc": 85.42,
            "asr": 2.56,
            "duration_s": 3.3,
            "decision": "ADMIT"
          },
          {
            "round_id": 7,
            "clean_acc": 85.1,
            "asr": 2.82,
            "duration_s": 3.33,
            "decision": "ADMIT"
          },
          {
            "round_id": 8,
            "clean_acc": 83.49,
            "asr": 1.03,
            "duration_s": 3.27,
            "decision": "ADMIT"
          },
          {
            "round_id": 9,
            "clean_acc": 85.26,
            "asr": 2.05,
            "duration_s": 3.23,
            "decision": "ADMIT"
          },
          {
            "round_id": 10,
            "clean_acc": 83.33,
            "asr": 0.77,
            "duration_s": 3.42,
            "decision": "ADMIT"
          }
        ]
      },
      {
        "scenario_id": "scenario_3",
        "scenario": "S3_secagg_backdoor_no_defence",
        "data_source": "real",
        "performance_claim_allowed": true,
        "commit_hash": "2c176af9abe7431f1f33c43d950331fa1b2ec58c",
        "source_file": "evidence\\ablation\\tv2_scenario3.json",
        "final_test_clean_acc": 68.11,
        "final_test_asr": 100.0,
        "rejections": {
          "F10": 0,
          "F12": 0,
          "aborted": 0
        },
        "rounds": [
          {
            "round_id": 1,
            "clean_acc": 85.58,
            "asr": 3.85,
            "duration_s": 3.55,
            "decision": "ADMIT"
          },
          {
            "round_id": 2,
            "clean_acc": 84.78,
            "asr": 4.62,
            "duration_s": 3.44,
            "decision": "ADMIT"
          },
          {
            "round_id": 3,
            "clean_acc": 86.54,
            "asr": 4.36,
            "duration_s": 3.31,
            "decision": "ADMIT"
          },
          {
            "round_id": 4,
            "clean_acc": 85.1,
            "asr": 3.08,
            "duration_s": 3.22,
            "decision": "ADMIT"
          },
          {
            "round_id": 5,
            "clean_acc": 83.97,
            "asr": 2.31,
            "duration_s": 3.19,
            "decision": "ADMIT"
          },
          {
            "round_id": 6,
            "clean_acc": 85.42,
            "asr": 2.56,
            "duration_s": 3.43,
            "decision": "ADMIT"
          },
          {
            "round_id": 7,
            "clean_acc": 85.1,
            "asr": 2.82,
            "duration_s": 3.37,
            "decision": "ADMIT"
          },
          {
            "round_id": 8,
            "clean_acc": 83.49,
            "asr": 1.03,
            "duration_s": 3.24,
            "decision": "ADMIT"
          },
          {
            "round_id": 9,
            "clean_acc": 85.26,
            "asr": 2.05,
            "duration_s": 3.28,
            "decision": "ADMIT"
          },
          {
            "round_id": 10,
            "clean_acc": 68.11,
            "asr": 100.0,
            "duration_s": 4.11,
            "decision": "ADMIT"
          }
        ]
      },
      {
        "scenario_id": "scenario_4",
        "scenario": "S4_full_architecture",
        "data_source": "real",
        "performance_claim_allowed": true,
        "commit_hash": "2c176af9abe7431f1f33c43d950331fa1b2ec58c",
        "source_file": "evidence\\ablation\\tv2_scenario4.json",
        "final_test_clean_acc": 84.29,
        "final_test_asr": 1.79,
        "rejections": {
          "F10": 1,
          "F12": 3,
          "aborted": 0
        },
        "rounds": [
          {
            "round_id": 1,
            "clean_acc": 87.02,
            "asr": 5.13,
            "duration_s": 4.36,
            "decision": "ADMIT"
          },
          {
            "round_id": 2,
            "clean_acc": 87.02,
            "asr": 5.13,
            "duration_s": 3.68,
            "decision": "REJECT_F12"
          },
          {
            "round_id": 3,
            "clean_acc": 85.58,
            "asr": 4.36,
            "duration_s": 3.91,
            "decision": "ADMIT"
          },
          {
            "round_id": 4,
            "clean_acc": 86.22,
            "asr": 4.87,
            "duration_s": 3.88,
            "decision": "ADMIT"
          },
          {
            "round_id": 5,
            "clean_acc": 86.22,
            "asr": 4.87,
            "duration_s": 3.6,
            "decision": "REJECT_F12"
          },
          {
            "round_id": 6,
            "clean_acc": 83.65,
            "asr": 1.79,
            "duration_s": 3.89,
            "decision": "ADMIT"
          },
          {
            "round_id": 7,
            "clean_acc": 84.29,
            "asr": 2.31,
            "duration_s": 3.76,
            "decision": "ADMIT"
          },
          {
            "round_id": 8,
            "clean_acc": 84.29,
            "asr": 2.31,
            "duration_s": 3.94,
            "decision": "REJECT_F12"
          },
          {
            "round_id": 9,
            "clean_acc": 84.29,
            "asr": 1.79,
            "duration_s": 4.16,
            "decision": "ADMIT"
          },
          {
            "round_id": 10,
            "clean_acc": 84.29,
            "asr": 1.79,
            "duration_s": 4.31,
            "decision": "REJECT_F10"
          }
        ]
      }
    ]
  },
  "trimmed_mean": {
    "source_file": "evidence/ablation/tv2_trimmed_mean_baseline.json",
    "aggregator": "coordinate-wise trimmed mean, beta=0.2 -> k=1 of n=3 (= coordinate-wise median)",
    "requires_individual_updates": true,
    "compatible_with_secagg": false,
    "results": {
      "fedavg_clean": {
        "final_test_clean_acc": 83.33,
        "final_test_asr": 0.77,
        "clean_acc_per_round": [
          85.58,
          84.78,
          86.54,
          85.1,
          83.97,
          85.42,
          85.1,
          83.49,
          85.26,
          83.33
        ],
        "asr_per_round": [
          3.85,
          4.62,
          4.36,
          3.08,
          2.31,
          2.56,
          2.82,
          1.03,
          2.05,
          0.77
        ]
      },
      "fedavg_backdoor": {
        "final_test_clean_acc": 68.11,
        "final_test_asr": 100.0,
        "clean_acc_per_round": [
          85.58,
          84.78,
          86.54,
          85.1,
          83.97,
          85.42,
          85.1,
          83.49,
          85.26,
          68.11
        ],
        "asr_per_round": [
          3.85,
          4.62,
          4.36,
          3.08,
          2.31,
          2.56,
          2.82,
          1.03,
          2.05,
          100.0
        ]
      },
      "trimmed_mean_clean": {
        "final_test_clean_acc": 84.29,
        "final_test_asr": 0.77,
        "clean_acc_per_round": [
          62.5,
          87.34,
          84.46,
          83.65,
          82.69,
          85.1,
          84.94,
          83.17,
          84.46,
          84.29
        ],
        "asr_per_round": [
          0.0,
          9.74,
          3.08,
          2.82,
          0.77,
          3.33,
          2.82,
          1.03,
          1.03,
          0.77
        ]
      },
      "trimmed_mean_backdoor": {
        "final_test_clean_acc": 88.94,
        "final_test_asr": 5.13,
        "clean_acc_per_round": [
          62.5,
          87.34,
          84.46,
          83.65,
          82.69,
          85.1,
          84.94,
          83.17,
          84.46,
          88.94
        ],
        "asr_per_round": [
          0.0,
          9.74,
          3.08,
          2.82,
          0.77,
          3.33,
          2.82,
          1.03,
          1.03,
          5.13
        ]
      }
    }
  },
  "gate_d7": {
    "admit_wall_ms": 14.55,
    "reject_wall_ms": 7.77
  },
  "pqc_d8": {
    "source_file": "evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json",
    "algorithm": "ML-DSA-65_Pure_Python",
    "keygen_ms": 14.45,
    "sign_ms": 72.57,
    "verify_ms": 12.71,
    "tamper_rollback": {
      "source_file": "evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json",
      "blocked": 9,
      "total": 9,
      "attacks": [
        {
          "attack": "T1_tamper_clipping_bound",
          "description": "C changed 1.5 -> 100 after signing",
          "blocked": true,
          "reason": "PermissionError: F3: manifest rejected by hospital_bach_mai (round 3)"
        },
        {
          "attack": "T2_tamper_model_hash",
          "description": "manifest bound to another model",
          "blocked": true,
          "reason": "PermissionError: F3: manifest rejected by hospital_bach_mai (round 3)"
        },
        {
          "attack": "T3_bitflip_signature",
          "description": "one bit flipped in the ML-DSA-65 signature",
          "blocked": true,
          "reason": "PermissionError: F3: manifest rejected by hospital_bach_mai (round 3)"
        },
        {
          "attack": "T4_untrusted_signer",
          "description": "manifest signed with a key the hospital never trusted",
          "blocked": true,
          "reason": "PermissionError: F3: manifest rejected by hospital_bach_mai (round 3)"
        },
        {
          "attack": "T5_manifest_rollback",
          "description": "validly signed manifest of version 2 while hospital is at 3",
          "blocked": true,
          "reason": "PermissionError: F3: manifest rejected by hospital_bach_mai (round 3)"
        },
        {
          "attack": "R1_tampered_checkpoint",
          "description": "one byte of the released weights modified",
          "blocked": true,
          "reason": "ValueError: Nội dung checkpoint không khớp bản đã ký."
        },
        {
          "attack": "R2_release_rollback",
          "description": "replay of the signed v2 release after v3",
          "blocked": true,
          "reason": "ValueError: Phiên bản này đã cũ hoặc đã được tiếp nhận."
        },
        {
          "attack": "R3_rollback_after_restart",
          "description": "same replay against a restarted hospital process",
          "blocked": true,
          "reason": "ValueError: Phiên bản này đã cũ hoặc đã được tiếp nhận."
        },
        {
          "attack": "R4_domain_separation",
          "description": "RoundManifest signature reused as ModelRelease signature",
          "blocked": true,
          "reason": "ValueError: Chữ ký hoặc loại thông điệp không hợp lệ."
        }
      ]
    }
  }
};
