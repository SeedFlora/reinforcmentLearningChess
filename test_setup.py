"""
Quick Test - Jalankan ini untuk test apakah setup sudah benar
"""

import sys
from pathlib import Path

def test_setup():
    print("="*50)
    print("   TEST SETUP CHESS AI VS AI")
    print("="*50)
    
    errors = []
    
    # Test 1: Python version
    print(f"\n✓ Python version: {sys.version}")
    
    # Test 2: python-chess
    try:
        import chess
        import chess.engine
        print("✓ python-chess terinstall")
    except ImportError:
        errors.append("python-chess tidak terinstall. Jalankan: pip install python-chess")
        print("✗ python-chess TIDAK terinstall")
    
    # Test 3: matplotlib
    try:
        import matplotlib
        print("✓ matplotlib terinstall")
    except ImportError:
        errors.append("matplotlib tidak terinstall. Jalankan: pip install matplotlib")
        print("✗ matplotlib TIDAK terinstall")
    
    # Test 4: pandas
    try:
        import pandas
        print("✓ pandas terinstall")
    except ImportError:
        errors.append("pandas tidak terinstall. Jalankan: pip install pandas")
        print("✗ pandas TIDAK terinstall")
    
    # Test 5: Stockfish
    stockfish_paths = [
        Path("stockfish/stockfish-windows-x86-64-avx2.exe"),
        Path("stockfish/stockfish-windows-x86-64-avx2/stockfish-windows-x86-64-avx2.exe"),
        Path("stockfish/stockfish/stockfish-windows-x86-64-avx2.exe"),
        Path("stockfish/stockfish.exe"),
    ]
    
    stockfish_found = None
    for path in stockfish_paths:
        if path.exists():
            stockfish_found = path
            break
    
    if stockfish_found:
        print(f"✓ Stockfish ditemukan: {stockfish_found}")
    else:
        errors.append("Stockfish tidak ditemukan. Jalankan: python download_stockfish.py")
        print("✗ Stockfish TIDAK ditemukan")
    
    # Test 6: Quick engine test
    if stockfish_found and 'chess' in dir():
        try:
            print("\nMenguji Stockfish engine...")
            engine = chess.engine.SimpleEngine.popen_uci(str(stockfish_found))
            board = chess.Board()
            result = engine.play(board, chess.engine.Limit(time=0.1))
            print(f"✓ Stockfish bekerja! Move pertama: {result.move}")
            engine.quit()
        except Exception as e:
            errors.append(f"Error saat menjalankan Stockfish: {e}")
            print(f"✗ Error Stockfish: {e}")
    
    # Summary
    print("\n" + "="*50)
    if errors:
        print("❌ ADA MASALAH YANG PERLU DIPERBAIKI:\n")
        for i, error in enumerate(errors, 1):
            print(f"  {i}. {error}")
    else:
        print("✅ SEMUA TEST BERHASIL!")
        print("\nAnda bisa menjalankan simulasi dengan:")
        print("  python main.py")
    print("="*50)
    
    return len(errors) == 0

if __name__ == "__main__":
    test_setup()
