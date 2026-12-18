#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (C) 2019 Quentin Peter

This file is part of WF_NTP.

WF_NTP is distributed under CC BY-NC-SA version 4.0. You should have
recieved a copy of the licence along with WF_NTP. If not, see
https://creativecommons.org/licenses/by-nc-sa/4.0/.
"""
import os
import json
import io
import multiprocessing as mp
import pytest
import shutil
import filecmp
import pandas as pd

from WF_NTP.WF_NTP_script import (
    Video, check_for_worms, extract_data, make_frame_segments, run_tracker,
    statistics, write_stats, print_example_frame, print_images)


def test_make_frame_segments_with_overlap():
    segments = make_frame_segments(0, 5000, 500, 250)

    assert segments[0] == (0, 500)
    assert segments[1] == (250, 500)
    assert segments[-1] == (4500, 500)
    assert len(segments) == 19


def test_make_frame_segments_uses_selected_start_and_range_length():
    assert make_frame_segments(1200, 1400, 500, 250) == [
        (1200, 500),
        (1450, 500),
        (1700, 500),
        (1950, 500),
        (2200, 400),
    ]


def test_make_frame_segments_includes_partial_final_segment():
    assert make_frame_segments(0, 501, 500, 250) == [
        (0, 500), (250, 251)]


def test_make_frame_segments_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        make_frame_segments(0, 1000, 500, 500)


def test_video_frame_limit_applies_after_start_frame(monkeypatch, tmp_path):
    class FakeVideoCapture:
        def __init__(self):
            self.position = None

        def get(self, _property):
            return 7500

        def set(self, _property, position):
            self.position = position

        def read(self):
            return True, "frame"

        def release(self):
            pass

    capture = FakeVideoCapture()
    video_path = tmp_path / "video.avi"
    video_path.write_bytes(b"")
    monkeypatch.setattr(
        "WF_NTP.WF_NTP_script.cv2.VideoCapture",
        lambda _filename: capture)
    video = Video({
        "video_filename": str(video_path),
        "start_frame": 3500,
        "limit_images_to": 500,
    })

    assert len(video) == 500
    assert video[0] == "frame"
    assert capture.position == 3500
    video.release()


def test_extract_data_handles_empty_track(tmp_path):
    track = pd.DataFrame(columns=[
        'particle', 'frame', 'x', 'y', 'eccentricity',
        'area_eccentricity', 'area'])
    settings = {
        'regions': {},
        'save_as': str(tmp_path),
        'video_filename': 'empty-segment.avi',
        'cutoff_filter': False,
    }

    results = extract_data(track, settings)

    assert results['particle_dataframe'].empty
    assert check_for_worms(results['particle_dataframe'].index) is False


def test_run_tracker_handles_segment_with_no_detections(
        monkeypatch, tmp_path):
    class FakeVideo:
        released = False

        def __init__(self, _settings, grey=False):
            pass

        def __getitem__(self, _index):
            return type('Frame', (), {'shape': (10, 10)})()

        def release(self):
            self.released = True

    video = FakeVideo({}, grey=True)
    monkeypatch.setattr('WF_NTP.WF_NTP_script.Video', lambda *args, **kwargs: video)
    monkeypatch.setattr(
        'WF_NTP.WF_NTP_script.save_settings', lambda _settings: None)
    monkeypatch.setattr(
        'WF_NTP.WF_NTP_script.track_all_locations',
        lambda *_args: ('example frame', [[], []]))
    settings = {
        'save_as': str(tmp_path),
        'video_filename': 'empty-segment.avi',
        'start_frame': 0,
        'min_track_length': 50,
        'frames_to_estimate_velocity': 49,
        'bend_threshold': 2.1,
        'regions': {},
        'cutoff_filter': False,
        'extra_filter': False,
        'limit_images_to': 500,
        'fps': 10,
        'stop_after_example_output': False,
    }

    print_data, bends = run_tracker(settings)

    assert print_data == 'example frame'
    assert bends is None
    assert video.released
    report = (tmp_path / 'results.txt').read_text()
    expected_fields = [
        'Total particles: 0',
        'BPM Mean: nan',
        'Bends in movie Mean: nan',
        'Speed Mean: nan',
        '90th Percentile speed Mean: nan',
        'Dist per bend Mean: nan',
        'Moving worms: 0',
        'Paralyzed worms: 0',
        'Total worms: 0',
        'Moving ratio: nan',
        'Area Mean: nan',
        'Round ratio Mean: nan',
        'Eccentricity Mean: nan',
        'Moving BPM Mean: nan',
    ]
    assert all(field in report for field in expected_fields)
    assert 'No worms detected' not in report


def test_statistics_handles_empty_subgroup():
    results = {
        'particle_dataframe': pd.DataFrame(
            columns=['Appears in frames', 'Moving']),
        'track': pd.DataFrame({'particle': [1], 'frame': [0]}),
    }

    stats = statistics(results, {'cutoff_filter': False})

    assert stats['count'] == 0
    assert stats['n_moving'] == 0
    assert pd.isna(stats['bpm_mean'])


def test_write_stats_keeps_metric_fields_for_empty_subgroup():
    results = {
        'particle_dataframe': pd.DataFrame(
            columns=['Appears in frames', 'Moving']),
        'track': pd.DataFrame(columns=['particle', 'frame']),
    }
    output = io.StringIO()

    write_stats(
        {'cutoff_filter': False},
        results,
        output,
        paralyzed_stats=False,
        prepend='Moving ',
        mask=[],
    )

    text = output.getvalue()
    assert 'Moving BPM Mean: nan' in text
    assert 'Moving Speed Mean: nan' in text


def test_run_tracker(tmpdir):
    """Test if we can recreate the output."""
    test_folder = os.path.dirname(__file__)
    test_output_folder = os.path.join(test_folder, 'test_output')
    with open(os.path.join(test_output_folder, 'settings.json')) as f:
        settings = json.load(f)
    os.chdir(test_folder)
    queue = mp.Queue()
    if not os.path.exists("test_output_tmp"):
        os.mkdir("test_output_tmp")
    try:
        settings['save_as'] = "test_output_tmp"
        settings["stdout prefix"] = "[1]"
        print_data, bends = run_tracker(settings, queue)
        print_example_frame(settings, *print_data)
        print_images(settings, bends)

        dircomp = filecmp.dircmp(
            'test_output', 'test_output_tmp',
            ignore=filecmp.DEFAULT_IGNORES + ['.DS_Store']
            )

        # Assert all the files in test_output are in test_output_tmp
        assert not dircomp.left_only

    finally:
        shutil.rmtree("test_output_tmp")


if __name__ == "__main__":
    pytest.main()
