"""
Script untuk mendownload Stockfish secara otomatis
"""

import urllib.request
import zipfile
import os
from pathlib import Path

def download_stockfish():
    """Download Stockfish untuk Windows"""
    
    # URL Stockfish (update jika perlu)
    stockfish_url = "https://github.com/official-stockfish/Stockfish/releases/download/sf_16.1/stockfish-windows-x86-64-avx2.zip"
    
    stockfish_dir = Path("stockfish")
    stockfish_dir.mkdir(exist_ok=True)
    
    zip_path = stockfish_dir / "stockfish.zip"
    
    print("Downloading Stockfish...")
    print(f"URL: {stockfish_url}")
    print("Ini mungkin memakan waktu beberapa menit...\n")
    
    try:
        # Download
        urllib.request.urlretrieve(stockfish_url, zip_path)
        print("Download selesai!")
        
        # Extract
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(stockfish_dir)
        
        # Hapus file zip
        os.remove(zip_path)
        
        print("\n✅ Stockfish berhasil diinstall!")
        print(f"Lokasi: {stockfish_dir.absolute()}")
        
        # List files
        print("\nFile yang ada:")
        for f in stockfish_dir.rglob("*"):
            if f.is_file():
                print(f"  - {f.relative_to(stockfish_dir)}")
                
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nSilakan download manual dari:")
        print("https://stockfishchess.org/download/")

if __name__ == "__main__":
    download_stockfish()
