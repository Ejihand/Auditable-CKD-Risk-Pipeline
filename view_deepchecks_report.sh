#!/bin/bash
# Script to view the deepchecks HTML report
# This ensures the HTTP server is running and opens the report correctly

REPORT_DIR="reports"
PORT=8000

# Find the most recent deepchecks HTML report (not standalone)
LATEST_REPORT=$(ls -t ${REPORT_DIR}/drift_report_*.html 2>/dev/null | grep -v standalone | head -1)

if [ -z "$LATEST_REPORT" ]; then
    echo "❌ No deepchecks HTML report found!"
    echo "   Run: python drift_detector.py"
    exit 1
fi

REPORT_NAME=$(basename "$LATEST_REPORT")
echo "📊 Found report: $REPORT_NAME"
echo ""

# Check if server is already running
if lsof -Pi :${PORT} -sTCP:LISTEN -t >/dev/null 2>&1 ; then
    echo "✅ HTTP server is already running on port ${PORT}"
else
    echo "🚀 Starting HTTP server on port ${PORT}..."
    cd "$REPORT_DIR"
    python3 -m http.server ${PORT} > /dev/null 2>&1 &
    SERVER_PID=$!
    sleep 2
    echo "✅ Server started (PID: $SERVER_PID)"
    echo "   To stop: kill $SERVER_PID"
    cd ..
fi

echo ""
echo "🌐 Opening report in browser..."
echo "   URL: http://localhost:${PORT}/${REPORT_NAME}"
echo ""
echo "📝 IMPORTANT:"
echo "   - Use the HTTP URL above (NOT file://)"
echo "   - Make sure you have internet connection (for CDN resources)"
echo "   - If it doesn't load, check browser console (F12) for errors"
echo ""

# Try to open in default browser
if command -v xdg-open > /dev/null; then
    xdg-open "http://localhost:${PORT}/${REPORT_NAME}" 2>/dev/null
elif command -v open > /dev/null; then
    open "http://localhost:${PORT}/${REPORT_NAME}" 2>/dev/null
else
    echo "Please manually open: http://localhost:${PORT}/${REPORT_NAME}"
fi

