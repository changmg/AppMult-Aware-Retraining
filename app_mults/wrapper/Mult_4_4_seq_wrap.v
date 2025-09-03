module mult_4x4_seq(clk, in, w, out);


parameter widthIn = 4;
parameter widthW = 4;


input clk;
input [widthIn - 1: 0] in;
input [widthW - 1: 0] w;
output reg [widthIn + widthW - 1: 0] out;


reg [widthIn - 1: 0] in_reg;
reg [widthW - 1: 0] w_reg;
reg [widthIn + widthW - 1: 0] out_reg;


Mult_4_4 Mult_4_4(
    .IN1(in_reg),
    .IN2(w_reg),
    .Out(out_reg)
);


always @(posedge clk)
begin
    in_reg <= in;
    w_reg <= w;
    out <= out_reg;
end


endmodule
