import argparse
import os
import h5py
import new_datasets as datasets
from mir.nn.data_storage import FramedRAMDataStorage, FramedH5DataStorage
import numpy as np
from extractors.cqt import CQTV2
from mir.extractors.misc import FrameCount
from mir import io


def create_jams_storage(rebuild_labels_only=False):
    jam = datasets.create_jam_dataset()
    cqt_h5_path = os.path.join('dataset', 'jams_cqt.h5d')
    xchord_h5_path = os.path.join('dataset', 'jams_xchord.h5d')

    if rebuild_labels_only and os.path.isfile(cqt_h5_path):
        print(f"Fast label-only rebuild: reading exact n_frame lengths from {cqt_h5_path}...")
        with h5py.File(cqt_h5_path, 'r') as f:
            lengths = f['length'][:]
        assert len(lengths) == len(jam.entries), (
            f"Length mismatch: {len(lengths)} in {cqt_h5_path} vs {len(jam.entries)} JAMS entries"
        )
        for entry, n_frame in zip(jam.entries, lengths):
            entry.append_data(int(n_frame), io.IntegerIO, 'n_frame')
        if os.path.exists(xchord_h5_path):
            os.remove(xchord_h5_path)
        storage_jam_xchord = FramedH5DataStorage('jams_xchord', dtype=np.int16)
        storage_jam_xchord.create_and_cache(jam.entries, 'xchord')
        print(f"Successfully rebuilt {xchord_h5_path} ({len(jam.entries)} songs).")
        return

    jam.append_extractor(CQTV2, 'cqt')
    jam.activate_proxy('cqt', thread_number=8, free=True)
    jam.append_extractor(FrameCount, 'n_frame', source='cqt')
    jam.activate_proxy('n_frame', thread_number=8, free=True)
    if rebuild_labels_only and os.path.exists(xchord_h5_path):
        os.remove(xchord_h5_path)
    storage_jam_xchord = FramedH5DataStorage('jams_xchord', dtype=np.int16)
    if not storage_jam_xchord.created:
        storage_jam_xchord.create_and_cache(jam.entries, 'xchord')
    storage_jam_cqt = FramedH5DataStorage('jams_cqt', dtype=np.int16)
    if not storage_jam_cqt.created:
        storage_jam_cqt.create_and_cache(jam.entries, 'cqt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Build real 1,217-song HDF5 storage (jams_xchord.h5d and jams_cqt.h5d)")
    parser.add_argument(
        '--rebuild_labels_only',
        action='store_true',
        help='Rebuild only dataset/jams_xchord.h5d from chordlab files using existing jams_cqt.h5d frame lengths (~15s).',
    )
    args = parser.parse_args()
    create_jams_storage(rebuild_labels_only=args.rebuild_labels_only)
