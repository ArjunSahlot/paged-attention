const colors = ['#7ce2ba', '#aab6fa', '#ffc783', '#eea4d1', '#91d8f2', '#d7df7e'];

export function requestColor(index: number): string {
  return colors[index % colors.length] ?? colors[0];
}
